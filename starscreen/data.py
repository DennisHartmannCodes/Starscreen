"""Turn i2d mosaics plus hand-made mask files into a training cache.

Each *epoch* is one observation: an i2d mosaic (the network input) paired with
an infill/mask file (the labels), matched by their shared filename stem, e.g.
``mosaic_05451005001_F444W_modB_pixscale60``.

Epochs are grouped into *fields* by the WCS reference point of their mosaic
grid. Within a field every epoch must sit on the same pixel grid, because the
per-field median image is computed pixel by pixel.

Cache layout written by :func:`prepare_dataset`::

    <out>/manifest.json
    <out>/epochs/<key>.image.npy    float16 (H, W)    normalized image, NaN where invalid
    <out>/epochs/<key>.valid.npy    bool    (H, W)    finite input and not LOWCOV
    <out>/epochs/<key>.target.npy   uint8   (C, H, W) one channel per TARGET_MASKS entry
    <out>/epochs/<key>.pos.npz      int32   (N, 2) pixel coords (subsampled) for patch sampling:
                                            one array per target mask (its positives), plus
                                            _BRIGHT (bright-star mask regions) and _DUST (hard negatives)
    <out>/fields/<field>.median.npy float16 (H, W)    nanmedian of the field's normalized epochs

With short-wavelength data (``sw_dirs``; mosaics registered onto the LW grid by
``python -m starscreen.register``) every epoch also gets:

    <out>/epochs/<key>.sw.npy          float16 (H, W)   normalized SW image, NaN where invalid
    <out>/fields/<field>.sw_median.npy float16 (H, W)   nanmedian of the field's SW epochs
"""

from __future__ import annotations

import json
import logging
import re
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage
from astropy.wcs import WCS, FITSFixedWarning

log = logging.getLogger(__name__)

# Masks the network learns. They overlap, so each is its own sigmoid channel
# (multi-label), not a class in a one-hot softmax. CV_MASK marks galaxies: it is
# identical across epochs because galaxies do not move, not because it comes
# from the footprint, so it is learned too.
TARGET_MASKS = ("PSF_MASK", "OFFMASK", "OUTLIER_MASK", "CV_MASK")
# Coverage mask, derived from the footprint of the whole time series; never learned.
# Its pixels are excluded from the input and the loss.
STATIC_MASKS = ("LOWCOV_MASK",)
INPUT_CHANNELS = ("image", "field_median", "difference", "valid")
SW_CHANNELS = ("sw_image", "sw_field_median", "sw_difference", "sw_valid")

MANIFEST_VERSION = 2
MAX_POS_COORDS = 200_000  # pixels kept per sampling category

# Patch-sampling categories besides the per-mask positives.
BRIGHT_MIN_AREA = 2000  # a connected PSF/OFFMASK region at least this big counts as a bright star
DUST_SMOOTH_SIGMA = 4.0  # px; smoothing before picking bright extended emission
DUST_PERCENTILE = 90.0  # "bright" = above this percentile of the smoothed, unmasked image
DUST_CLEARANCE = 8  # px; hard negatives keep at least this distance from every mask

_KEY_RE = re.compile(r"^(mosaic_\d+_[A-Za-z0-9]+_mod[A-Za-z]+_pixscale\d+)_")


@dataclass
class Epoch:
    key: str
    field: str
    mask_path: str
    i2d_path: str
    sw_path: str | None = None


def sw_key(key: str, sw_filter: str) -> str:
    """The SW partner's key: same visit, module and pixel scale, other filter."""
    return re.sub(r"^(mosaic_\d+_)[A-Za-z0-9]+(_mod)", rf"\g<1>{sw_filter}\g<2>", key)


def epoch_key(path: str | Path) -> str | None:
    """Shared stem of a mosaic's i2d and mask files, or None if unrecognized."""
    m = _KEY_RE.match(Path(path).name)
    return m.group(1) if m else None


def field_id(header: fits.Header) -> str:
    """Field name from the grid's reference sky position (rounded to ~3.6")."""
    return f"ra{header['CRVAL1']:.3f}_dec{header['CRVAL2']:+.3f}"


def _celestial_wcs(header: fits.Header) -> WCS:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header, naxis=2)


def check_same_grid(a: fits.Header, b: fits.Header, what: str) -> None:
    """Raise if two image headers do not describe the same pixel grid."""
    shape_a = (a["NAXIS2"], a["NAXIS1"])
    shape_b = (b["NAXIS2"], b["NAXIS1"])
    wa, wb = _celestial_wcs(a), _celestial_wcs(b)
    same = (
        shape_a == shape_b
        and np.allclose(wa.wcs.crval, wb.wcs.crval, rtol=0, atol=1e-7)
        and np.allclose(wa.wcs.crpix, wb.wcs.crpix, rtol=0, atol=1e-3)
        and np.allclose(wa.pixel_scale_matrix, wb.pixel_scale_matrix, rtol=1e-6, atol=1e-12)
    )
    if not same:
        raise ValueError(
            f"{what}: different pixel grids "
            f"(shapes {shape_a} vs {shape_b}, CRVAL {wa.wcs.crval} vs {wb.wcs.crval}, "
            f"CRPIX {wa.wcs.crpix} vs {wb.wcs.crpix}). Reproject the i2d onto the mask grid first."
        )


def _index_i2d(dirs: list[str | Path]) -> dict[str, Path]:
    by_key: dict[str, Path] = {}
    for d in dirs:
        for p in sorted(Path(d).expanduser().rglob("*_i2d.fits")):
            k = epoch_key(p)
            if k is None:
                continue
            if k in by_key and by_key[k].resolve() != p.resolve():
                raise ValueError(f"Two i2d files for {k}: {by_key[k]} and {p}")
            by_key[k] = p
    return by_key


def find_epochs(
    mask_dir: str | Path,
    i2d_dirs: list[str | Path],
    field_map: dict[str, str] | None = None,
) -> tuple[list[Epoch], list[str]]:
    """Pair every mask file in ``mask_dir`` with its i2d mosaic.

    ``i2d_dirs`` are searched recursively for ``*_i2d.fits``. ``field_map``
    optionally maps epoch key -> field name, overriding the WCS-based grouping.

    Returns the paired epochs and the keys of mask files with no i2d found.
    """
    i2d_by_key = _index_i2d(i2d_dirs)

    epochs, missing = [], []
    for mp in sorted(Path(mask_dir).expanduser().glob("*.fits")):
        k = epoch_key(mp)
        if k is None:
            log.warning("Skipping %s: filename does not match mosaic_<obs>_<filter>_<module>_pixscale<N>_*", mp.name)
            continue
        if k not in i2d_by_key:
            missing.append(k)
            continue
        if field_map and k in field_map:
            field = field_map[k]
        else:
            field = field_id(fits.getheader(mp, 0))
        epochs.append(Epoch(k, field, str(mp), str(i2d_by_key[k])))
    return epochs, missing


def robust_asinh(image: np.ndarray, valid: np.ndarray, stretch: float = 5.0) -> tuple[np.ndarray, dict]:
    """Per-image normalization: asinh((x - median) / (stretch * sigma_MAD)).

    Computed per epoch, so fields and epochs with very different brightness and
    background end up on a comparable scale. Faint emission stays near-linear,
    bright stars are compressed logarithmically.
    """
    v = image[valid]
    if v.size == 0:
        raise ValueError("image has no valid pixels")
    v = v[:: max(1, v.size // 2_000_000)]  # subsample for speed; the stats barely change
    med = float(np.median(v))
    sigma = 1.4826 * float(np.median(np.abs(v - med)))
    if not np.isfinite(sigma) or sigma <= 0:
        sigma = float(np.std(v)) or 1.0
    out = np.arcsinh((image - med) / (stretch * sigma)).astype(np.float32)
    out[~valid] = np.nan
    return out, {"median": med, "sigma_mad": sigma, "stretch": stretch}


def _coords(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    yx = np.argwhere(mask).astype(np.int32)
    if len(yx) > MAX_POS_COORDS:
        yx = yx[rng.choice(len(yx), MAX_POS_COORDS, replace=False)]
    return yx


def bright_star_mask(target: np.ndarray) -> np.ndarray:
    """Pixels of connected PSF/OFFMASK regions of at least BRIGHT_MIN_AREA pixels."""
    star = target[TARGET_MASKS.index("PSF_MASK")].astype(bool) | target[TARGET_MASKS.index("OFFMASK")].astype(bool)
    labels, n = ndimage.label(star)
    if n == 0:
        return np.zeros_like(star)
    big = np.flatnonzero(np.bincount(labels.ravel())[1:] >= BRIGHT_MIN_AREA) + 1
    return np.isin(labels, big)


def dust_mask(image: np.ndarray, target: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Hard negatives: bright, smooth emission well away from every mask (mostly dust).

    Smoothing first means compact sources count less than extended emission.
    """
    w = valid.astype(np.float32)
    num = ndimage.gaussian_filter(np.where(valid, image, 0).astype(np.float32), DUST_SMOOTH_SIGMA)
    den = ndimage.gaussian_filter(w, DUST_SMOOTH_SIGMA)
    smooth = num / np.maximum(den, 1e-6)
    masked = target.any(0)
    far = ndimage.distance_transform_edt(~masked) > DUST_CLEARANCE if masked.any() else np.ones_like(valid)
    clear = valid & far
    if not clear.any():
        return clear
    return clear & (smooth > np.percentile(smooth[clear], DUST_PERCENTILE))


def _sampling_coords(image, target, valid, rng) -> dict[str, np.ndarray]:
    out = {name: _coords(target[c].astype(bool) & valid, rng) for c, name in enumerate(TARGET_MASKS)}
    out["_BRIGHT"] = _coords(bright_star_mask(target) & valid, rng)
    out["_DUST"] = _coords(dust_mask(image, target, valid), rng)
    return out


def _bbox(valid: np.ndarray) -> list[int]:
    rows, cols = np.flatnonzero(valid.any(1)), np.flatnonzero(valid.any(0))
    return [int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1]


def prepare_epoch(epoch: Epoch, epoch_dir: Path, stretch: float = 5.0, seed: int = 0) -> dict:
    """Normalize one epoch (and its SW partner, if any) and write its arrays. Returns its manifest record."""
    with fits.open(epoch.i2d_path) as h:
        sci = h["SCI"].data.astype(np.float32)
        sci_header = h["SCI"].header
    with fits.open(epoch.mask_path) as h:
        mask_header = h[0].header
        target = np.stack([h[n].data.astype(bool) for n in TARGET_MASKS]).astype(np.uint8)
        lowcov = h["LOWCOV_MASK"].data.astype(bool)
    check_same_grid(sci_header, mask_header, epoch.key)

    valid = np.isfinite(sci) & ~lowcov
    image, stats = robust_asinh(sci, valid, stretch)
    del sci

    base = epoch_dir / epoch.key
    sw_stats = None
    if epoch.sw_path:
        with fits.open(epoch.sw_path) as h:
            sw = h["SCI"].data.astype(np.float32)
            check_same_grid(sci_header, h["SCI"].header, f"{epoch.key} vs SW {Path(epoch.sw_path).name}")
        sw_valid = valid & np.isfinite(sw)
        sw_image, sw_stats = robust_asinh(sw, sw_valid, stretch)
        np.save(f"{base}.sw.npy", sw_image.astype(np.float16))
        del sw, sw_image
    np.save(f"{base}.image.npy", image.astype(np.float16))
    np.save(f"{base}.valid.npy", valid)
    np.save(f"{base}.target.npy", target)
    coords = _sampling_coords(image, target, valid, np.random.default_rng(seed))
    np.savez(f"{base}.pos.npz", **coords)

    n_valid = int(valid.sum())
    return {
        **asdict(epoch),
        "shape": list(image.shape),
        "valid_bbox": _bbox(valid),
        "n_valid": n_valid,
        "positives": {n: int((target[c].astype(bool) & valid).sum()) for c, n in enumerate(TARGET_MASKS)},
        "sampling_pixels": {k: len(v) for k, v in coords.items() if k.startswith("_")},
        "norm": stats,
        "sw_norm": sw_stats,
    }


def build_field_median(keys: list[str], epoch_dir: Path, out_path: Path, rows: int = 256, kind: str = "image") -> None:
    """Pixelwise nanmedian of a field's normalized epochs (``kind`` "image" or "sw"), in row blocks."""
    images = [np.load(epoch_dir / f"{k}.{kind}.npy", mmap_mode="r") for k in keys]
    shape = images[0].shape
    if any(im.shape != shape for im in images):
        raise ValueError(f"Epochs {keys} of one field have different shapes")
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=shape)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns outside the footprint
        for r in range(0, shape[0], rows):
            block = np.stack([im[r : r + rows].astype(np.float32) for im in images])
            out[r : r + rows] = np.nanmedian(block, axis=0)
    out.flush()
    del out


def prepare_dataset(
    mask_dir: str | Path,
    i2d_dirs: list[str | Path],
    out_dir: str | Path,
    field_map: dict[str, str] | None = None,
    stretch: float = 5.0,
    overwrite: bool = False,
    sw_dirs: list[str | Path] | None = None,
    sw_filter: str = "F200W",
) -> dict:
    """Build (or update) the training cache. Returns the manifest.

    With ``sw_dirs``, every epoch also needs its SW partner (registered onto the LW
    grid); epochs without one are skipped and listed in ``missing_sw``.
    """
    out_dir = Path(out_dir)
    epoch_dir, field_dir = out_dir / "epochs", out_dir / "fields"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    field_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"

    old = {}
    if manifest_path.exists() and not overwrite:
        prev = json.loads(manifest_path.read_text())
        if prev.get("stretch") == stretch and prev.get("version") == MANIFEST_VERSION:
            old = {e["key"]: e for e in prev["epochs"]}

    epochs, missing = find_epochs(mask_dir, i2d_dirs, field_map)
    for k in missing:
        log.warning("No i2d mosaic found for %s; skipped", k)
    missing_sw = []
    if sw_dirs:
        sw_by_key = _index_i2d(sw_dirs)
        kept = []
        for ep in epochs:
            p = sw_by_key.get(sw_key(ep.key, sw_filter))
            if p is None:
                missing_sw.append(ep.key)
                log.warning("No registered %s mosaic for %s; skipped (run python -m starscreen.register)", sw_filter, ep.key)
                continue
            ep.sw_path = str(p)
            kept.append(ep)
        epochs = kept
    if not epochs:
        raise FileNotFoundError("No mask file could be paired with an i2d mosaic" + (" and a SW mosaic" if sw_dirs else ""))

    records = []
    for i, ep in enumerate(epochs, 1):
        prev = old.get(ep.key)
        cached = all((epoch_dir / f"{ep.key}.{s}").exists() for s in ("image.npy", "valid.npy", "target.npy", "pos.npz"))
        if ep.sw_path:
            cached = cached and (epoch_dir / f"{ep.key}.sw.npy").exists()
        if (prev and cached and prev["mask_path"] == ep.mask_path and prev["i2d_path"] == ep.i2d_path
                and prev.get("sw_path") == ep.sw_path):
            log.info("[%d/%d] %s cached", i, len(epochs), ep.key)
            records.append({**prev, "field": ep.field})
            continue
        log.info("[%d/%d] %s -> field %s", i, len(epochs), ep.key, ep.field)
        records.append(prepare_epoch(ep, epoch_dir, stretch, seed=i))

    fields: dict[str, list[str]] = {}
    for r in records:
        fields.setdefault(r["field"], []).append(r["key"])
    for field, keys in fields.items():
        if len(keys) == 1:
            log.warning("Field %s has one epoch; its median equals the image and the difference channel is zero", field)
        log.info("Field %s: median of %d epochs", field, len(keys))
        build_field_median(keys, epoch_dir, field_dir / f"{field}.median.npy")
        if sw_dirs:
            build_field_median(keys, epoch_dir, field_dir / f"{field}.sw_median.npy", kind="sw")

    manifest = {
        "version": MANIFEST_VERSION,
        "target_masks": list(TARGET_MASKS),
        "input_channels": list(INPUT_CHANNELS) + (list(SW_CHANNELS) if sw_dirs else []),
        "sw_filter": sw_filter if sw_dirs else None,
        "stretch": stretch,
        "epochs": records,
        "fields": fields,
        "missing_i2d": missing,
        "missing_sw": missing_sw,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_manifest(cache_dir: str | Path) -> dict:
    m = json.loads((Path(cache_dir) / "manifest.json").read_text())
    if m.get("version") != MANIFEST_VERSION:
        raise ValueError(f"Cache {cache_dir} has manifest version {m.get('version')}, expected {MANIFEST_VERSION}; "
                         "rerun python -m starscreen.prepare")
    return m
