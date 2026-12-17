"""Predict masks for whole i2d mosaics and write them as FITS.

Give every epoch of a field together: the field median (an input channel) is
computed from all epochs given for that field, as in training. Inputs are
grouped into fields automatically by their WCS.

    uv run python -m starscreen.predict runs/field-X/best.pt ~/data/newfield/ --out predictions

Inputs may be i2d files or directories (searched for *_i2d.fits). One output
per epoch, ``<out>/<name>_predmask.fits``, on the i2d's pixel grid and WCS:

    PRIMARY        header only: SRCFILE, MODEL, THRESHn, NFLDEPO (epochs in median), LOWCOV source
    PSF_MASK ...   uint8 0/1, one extension per learned mask (probability > threshold)
    VALID          uint8, 1 where a prediction was made (finite input, not LOWCOV)
    PROB_PSF_MASK  float32 probabilities, NaN where not valid (skip with --no-probs)

``--masks DIR`` points to hand-made mask files (as used for training). For any
epoch that has one, its LOWCOV_MASK is excluded exactly as in training and the
prediction is scored against the hand-made masks. Without it, LOWCOV cannot be
reproduced (it is built from the whole time series, not one i2d), so masks are
predicted wherever the input is finite; predictions in low-coverage areas the
model never trained on are less reliable.

Variability filter (on by default for CV_MASK, the galaxy mask): galaxies do not
change between epochs, dust does. With at least ``--min-var-epochs`` epochs of a
field, each connected CV_MASK region is removed unless at least a quarter of its
pixels change between epochs by less than ``--variability-cut`` times the field's
typical (background) change. Change is measured relative to noise plus 5% of the brightness, so
bright static galaxies are not penalised. PROB_* extensions stay unfiltered.
Not applied to PSF_MASK or OFFMASK: spikes rotate between epochs as the
telescope's position angle changes, so real stars would look variable.
"""

from __future__ import annotations

import argparse
import datetime
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from astropy.io import fits
from scipy import ndimage

from .data import _celestial_wcs, check_same_grid, epoch_key, field_id, robust_asinh, sw_key
from .dataset import make_input
from .train import load_model, pick_device

log = logging.getLogger(__name__)


@dataclass
class Epoch:
    name: str
    path: Path
    header: fits.Header
    image: np.ndarray  # normalized, NaN where invalid
    valid: np.ndarray
    truth: dict[str, np.ndarray] | None = None
    lowcov_from: str | None = None
    z: np.ndarray | None = None  # float16, (sci - median) / pixel noise, for the variability filter
    sw: np.ndarray | None = None  # normalized SW image on this grid, NaN where invalid
    sw_path: Path | None = None


VAR_SYSTEMATIC = 0.05  # fractional change treated as non-variable (alignment, PSF, calibration)
# A region is scored by this percentile of its pixels' scatter. Mask regions are drawn generously
# around galaxies, often over varying dust; a low percentile asks "does it contain a static core?".
VAR_PERCENTILE = 25


def noise_scaled(sci: np.ndarray) -> np.ndarray:
    """(sci - median) / pixel noise, the noise estimated from neighbouring-pixel differences.

    Differences between neighbours ignore large-scale structure (dust, galaxies), so
    this measures the pixel noise even in crowded or dusty fields.
    """
    finite = sci[np.isfinite(sci)]
    med = float(np.median(finite[:: max(1, finite.size // 2_000_000)]))
    d = (sci[:, 1:] - sci[:, :-1])
    d = d[np.isfinite(d)]
    d = d[:: max(1, d.size // 2_000_000)]
    sigma = 1.4826 * float(np.median(np.abs(d - np.median(d)))) / np.sqrt(2)
    return ((sci - med) / (sigma if sigma > 0 else 1.0)).astype(np.float16)


def temporal_scatter(zs: list[np.ndarray], rows: int = 256) -> np.ndarray:
    """Per-pixel change between epochs, in units of the field's typical (background) change.

    Robust scatter across epochs (MAD), divided by sqrt(1 + (VAR_SYSTEMATIC * level)^2)
    so a bright pixel may change by a few percent without counting as variable, then
    normalised by its median over the field (mostly background), so ~1 means "as
    stable as empty sky". NaN where fewer than two epochs have data.
    """
    import warnings

    out = np.empty(zs[0].shape, np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for r in range(0, out.shape[0], rows):
            block = np.stack([z[r : r + rows].astype(np.float32) for z in zs])
            level = np.nanmedian(block, axis=0)
            mad = 1.4826 * np.nanmedian(np.abs(block - level), axis=0)
            mad[np.isfinite(block).sum(0) < 2] = np.nan
            out[r : r + rows] = mad / np.sqrt(1 + (VAR_SYSTEMATIC * level) ** 2)
        baseline = np.nanmedian(out[::4, ::4])
    return out / baseline if baseline > 0 else out


def drop_variable_regions(mask: np.ndarray, scatter: np.ndarray, cut: float) -> tuple[np.ndarray, int]:
    """Remove connected regions of ``mask`` whose VAR_PERCENTILE-th percentile of temporal scatter is >= ``cut``.

    I.e. a region survives if at least a quarter of it is stable: a galaxy with a generous
    outline over varying dust keeps its static core, a patch of dust varies throughout.
    """
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask, 0
    idx = np.arange(1, n + 1)
    region_scatter = np.asarray(ndimage.labeled_comprehension(
        np.nan_to_num(scatter, nan=0.0), labels, idx, lambda v: np.percentile(v, VAR_PERCENTILE), float, 0.0))
    drop = idx[region_scatter >= cut]
    return mask & ~np.isin(labels, drop), len(drop)


def find_inputs(inputs: list[str | Path]) -> list[Path]:
    paths = []
    for p in map(lambda s: Path(s).expanduser(), inputs):
        if p.is_dir():
            paths.extend(sorted(p.rglob("*_i2d.fits")))
        elif p.exists():
            paths.append(p)
        else:
            raise FileNotFoundError(p)
    if not paths:
        raise FileNotFoundError(f"No i2d files found in {inputs}")
    return sorted(set(paths))


def _mask_files(mask_dir: str | Path | None) -> dict[str, Path]:
    if not mask_dir:
        return {}
    out = {}
    for p in sorted(Path(mask_dir).expanduser().glob("*.fits")):
        k = epoch_key(p)
        if k:
            out[k] = p
    return out


def load_sw(path: Path, header: fits.Header, valid: np.ndarray, stretch: float) -> np.ndarray:
    """A registered SW mosaic (python -m starscreen.register), normalized as in training."""
    with fits.open(path) as h:
        sw = h["SCI"].data.astype(np.float32)
        check_same_grid(header, h["SCI"].header, f"SW {path.name}")
    sw_valid = valid & np.isfinite(sw)
    image, _ = robust_asinh(sw, sw_valid, stretch)
    return image.astype(np.float16).astype(np.float32)


def load_epoch(path: Path, stretch: float, mask_file: Path | None, target_masks: list[str]) -> Epoch:
    with fits.open(path) as h:
        sci = h["SCI"].data.astype(np.float32)
        header = h["SCI"].header.copy()
    valid = np.isfinite(sci)
    truth, lowcov_from = None, None
    if mask_file is not None:
        with fits.open(mask_file) as h:
            check_same_grid(header, h[0].header, path.name)
            valid &= ~h["LOWCOV_MASK"].data.astype(bool)
            truth = {n: h[n].data.astype(bool) for n in target_masks}
        lowcov_from = str(mask_file)
    image, _ = robust_asinh(sci, valid, stretch)
    # Training stored normalized images as float16; match that rounding.
    image = image.astype(np.float16).astype(np.float32)
    return Epoch(epoch_key(path) or path.stem.removesuffix("_i2d"), path, header, image, valid, truth, lowcov_from,
                 z=noise_scaled(np.where(valid, sci, np.nan)))


def group_fields(epochs: list[Epoch]) -> dict[str, list[Epoch]]:
    groups: dict[str, list[Epoch]] = {}
    for e in epochs:
        # Same sky position is not enough: other filters or pixel scales share it on a different grid.
        key = f"{field_id(e.header)}_{e.header['NAXIS1']}x{e.header['NAXIS2']}"
        groups.setdefault(key, []).append(e)
    for name, members in groups.items():
        for e in members[1:]:
            check_same_grid(members[0].header, e.header, f"field {name}: {e.path.name} vs {members[0].path.name}")
    return groups


def field_median(images: list[np.ndarray], rows: int = 256) -> np.ndarray:
    """Pixelwise nanmedian across epochs, in row blocks (as in training)."""
    out = np.empty(images[0].shape, np.float32)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for r in range(0, out.shape[0], rows):
            out[r : r + rows] = np.nanmedian(np.stack([im[r : r + rows] for im in images]), axis=0)
    return out.astype(np.float16).astype(np.float32)


def _window(n: int) -> np.ndarray:
    """1D blending weight: high in the middle of a tile, small but non-zero at its edges."""
    return np.maximum(np.sin(np.pi * (np.arange(n) + 0.5) / n), 1e-3).astype(np.float32)


def _starts(length: int, size: int, stride: int) -> list[int]:
    if length <= size:
        return [0]
    s = list(range(0, length - size + 1, stride))
    if s[-1] != length - size:
        s.append(length - size)
    return s


# The 8 rotations/flips of a square; each pair is (forward, inverse) on the last two axes.
_DIHEDRAL = [
    (lambda t, k=k, f=f: torch.rot90(t.flip(-1) if f else t, k, (-2, -1)),
     lambda t, k=k, f=f: (lambda u: u.flip(-1) if f else u)(torch.rot90(t, -k, (-2, -1))))
    for f in (False, True)
    for k in range(4)
]


@torch.no_grad()
def predict_probs(
    model: torch.nn.Module,
    image: np.ndarray,
    median: np.ndarray,
    valid: np.ndarray,
    patch_size: int = 256,
    overlap: int = 64,
    batch_size: int = 8,
    device: torch.device | str = "cpu",
    tta: bool = False,
    sw: np.ndarray | None = None,
    sw_median: np.ndarray | None = None,
) -> np.ndarray:
    """Per-mask probabilities (C, H, W) for a whole mosaic, from overlapping blended tiles.

    Tiles overlap by ``overlap`` pixels and are blended with a sine window, so
    there are no seams at tile borders. Invalid pixels get probability 0.
    """
    model.eval()
    device = torch.device(device)
    H, W = image.shape
    ph, pw = min(patch_size, H), min(patch_size, W)
    stride = max(1, patch_size - overlap)
    win = np.outer(_window(ph), _window(pw))
    acc, wsum = None, np.zeros((H, W), np.float32)
    transforms = _DIHEDRAL if tta else _DIHEDRAL[:1]

    tiles = [(y, x) for y in _starts(H, ph, stride) for x in _starts(W, pw, stride) if valid[y : y + ph, x : x + pw].any()]
    for b in range(0, len(tiles), batch_size):
        batch = tiles[b : b + batch_size]
        xs = []
        for y, x in batch:
            sl = np.s_[y : y + ph, x : x + pw]
            extra = (sw[sl], sw_median[sl]) if sw is not None else ()
            xs.append(make_input(image[sl], median[sl], valid[sl], *extra)[0])
        xs = np.stack(xs)
        xt = torch.from_numpy(xs).to(device)
        prob = sum(inv(torch.sigmoid(model(fwd(xt)))) for fwd, inv in transforms) / len(transforms)
        prob = prob.float().cpu().numpy()
        if acc is None:
            acc = np.zeros((prob.shape[1], H, W), np.float32)
        for (y, x), p in zip(batch, prob):
            acc[:, y : y + ph, x : x + pw] += p * win
            wsum[y : y + ph, x : x + pw] += win
    if acc is None:  # nothing valid
        n_out = model.head.out_channels
        return np.zeros((n_out, H, W), np.float32)
    probs = acc / np.maximum(wsum, 1e-12)
    probs[:, ~valid] = 0.0
    return probs


def score(pred: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> dict:
    t = truth & valid
    p = pred & valid
    tp, fp, fn = int((p & t).sum()), int((p & ~t).sum()), int((~p & t).sum())

    def r(a, b):
        return a / b if b else float("nan")

    return {"precision": r(tp, tp + fp), "recall": r(tp, tp + fn), "f1": r(2 * tp, 2 * tp + fp + fn), "iou": r(tp, tp + fp + fn)}


def write_fits(
    path: Path,
    epoch: Epoch,
    probs: np.ndarray,
    binary: dict[str, np.ndarray],
    thresholds: dict[str, float],
    names: list[str],
    meta: dict,
    with_probs: bool = True,
) -> None:
    wcs_header = _celestial_wcs(epoch.header).to_header()
    primary = fits.PrimaryHDU()
    ph = primary.header
    ph["ORIGIN"] = ("starscreen", "predicted masks")
    ph["DATE"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    # Long values (paths) carry no comment, so FITS can store them whole with CONTINUE cards.
    ph["SRCFILE"] = str(epoch.path)
    ph["MODEL"] = str(meta["checkpoint"])
    ph["MODEPOCH"] = (meta["model_epoch"], "training epoch of checkpoint")
    ph["NFLDEPO"] = (meta["field_epochs"], "epochs in field median")
    ph["TTA"] = (meta["tta"], "8-fold rotation/flip test-time augmentation")
    ph["SWSRC"] = str(epoch.sw_path) if epoch.sw_path else "none"
    ph["LOWCOV"] = epoch.lowcov_from or "none"
    ph["VARCUT"] = (meta.get("variability_cut") or 0.0, "variability filter cut (0 = off)")
    ph["VARMASKS"] = (",".join(meta.get("variability_masks") or []) or "none", "masks filtered by variability")
    for n, k in (meta.get("dropped") or {}).items():
        ph[f"VARDRP{names.index(n) + 1}"] = (k, f"{n} regions removed as variable")
    for i, n in enumerate(names):
        ph[f"THRESH{i + 1}"] = (thresholds[n], f"{n} probability threshold")
    for k in ("CRVAL1", "CRVAL2"):
        ph[k] = epoch.header[k]

    hdus = [primary]
    for c, n in enumerate(names):
        hdus.append(fits.ImageHDU(binary[n].astype(np.uint8), header=wcs_header, name=n))
    hdus.append(fits.ImageHDU(epoch.valid.astype(np.uint8), header=wcs_header, name="VALID"))
    if with_probs:
        for c, n in enumerate(names):
            p = probs[c].copy()
            p[~epoch.valid] = np.nan
            hdus.append(fits.ImageHDU(p, header=wcs_header, name=f"PROB_{n}"))
    fits.HDUList(hdus).writeto(path, overwrite=True)


def parse_thresholds(values: list[str] | None, names: list[str], default: float) -> dict[str, float]:
    """``0.4`` sets all masks; ``PSF_MASK=0.3`` sets one. Later values win."""
    out = dict.fromkeys(names, default)
    for v in values or []:
        if "=" in v:
            k, t = v.split("=", 1)
            if k not in out:
                raise ValueError(f"Unknown mask {k!r}; choose from {names}")
            out[k] = float(t)
        else:
            out = dict.fromkeys(names, float(v))
    for k, t in out.items():
        if not 0 < t < 1:
            raise ValueError(f"Threshold for {k} must be between 0 and 1, got {t}")
    return out


def predict(
    checkpoint: str | Path,
    inputs: list[str | Path],
    out_dir: str | Path = "predictions",
    mask_dir: str | Path | None = None,
    thresholds: list[str] | None = None,
    overlap: int = 64,
    batch_size: int = 8,
    tta: bool = False,
    device: str = "auto",
    with_probs: bool = True,
    overwrite: bool = False,
    per_epoch: bool = False,
    variability_cut: float | None = 2.0,
    variability_masks: tuple[str, ...] = ("CV_MASK",),
    min_var_epochs: int = 5,
    sw_inputs: list[str | Path] | None = None,
) -> list[dict]:
    """Predict every epoch in ``inputs`` and write one FITS each. Returns per-epoch results.

    ``per_epoch`` treats each epoch as its own field (median = image, difference = 0).
    Use it for models trained on single-epoch fields, which never saw a real
    difference channel.

    ``variability_cut`` (None or 0 disables) removes connected regions of
    ``variability_masks`` that change between epochs, for fields with at least
    ``min_var_epochs`` epochs; see the module docstring.

    Models trained with SW channels need ``sw_inputs``: files or directories of SW
    mosaics registered onto each epoch's grid (python -m starscreen.register).
    """
    dev = pick_device(device)
    model, ckpt = load_model(checkpoint, dev)
    names, stretch = ckpt["target_masks"], ckpt["stretch"]
    unknown = [m for m in variability_masks if m not in names]
    if unknown:
        raise ValueError(f"Variability masks {unknown} are not outputs of this model: {names}")
    patch = ckpt["config"]["patch_size"]
    thr = parse_thresholds(thresholds, names, ckpt["config"].get("threshold", 0.5))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = _mask_files(mask_dir)

    paths = find_inputs(inputs)
    log.info("%d i2d mosaic(s); model %s (epoch %s) on %s", len(paths), checkpoint, ckpt.get("epoch"), dev)
    sw_filter = ckpt.get("sw_filter")
    uses_sw = "sw_image" in ckpt.get("input_channels", [])
    if uses_sw and not sw_inputs:
        raise ValueError(f"This model also takes {sw_filter} images: pass them with --sw "
                         "(registered onto the LW grid by python -m starscreen.register)")
    if not uses_sw and sw_inputs:
        log.warning("This model has no SW input channels; --sw ignored")
    sw_by_key = {epoch_key(p): p for p in find_inputs(sw_inputs)} if uses_sw else {}
    # A folder can hold both filters; the LW epochs are the ones that are not the SW filter.
    if uses_sw:
        sw_files = set(sw_by_key.values())
        paths = [p for p in paths if p not in sw_files and f"_{sw_filter}_".upper() not in p.name.upper()]
    epochs = []
    for p in paths:
        e = load_epoch(p, stretch, masks.get(epoch_key(p) or ""), names)
        if uses_sw:
            sp = sw_by_key.get(sw_key(e.name, sw_filter))
            if sp is None:
                raise FileNotFoundError(f"No registered {sw_filter} mosaic for {e.name} in {sw_inputs}")
            e.sw, e.sw_path = load_sw(sp, e.header, e.valid, stretch), sp
        epochs.append(e)
    results = []
    groups = {e.name: [e] for e in epochs} if per_epoch else group_fields(epochs)
    for field, members in groups.items():
        if len(members) == 1 and not per_epoch:
            log.warning("Field %s: only one epoch given, so the difference channel is zero. "
                        "Pass every epoch of the field together.", field)
        median = field_median([e.image for e in members])
        sw_median = field_median([e.sw for e in members]) if uses_sw else None
        scatter = None
        if variability_cut and len(members) >= min_var_epochs:
            scatter = temporal_scatter([e.z for e in members])
        elif variability_cut and not per_epoch:
            log.warning("Field %s: %d epoch(s), fewer than %d; variability filter skipped",
                        field, len(members), min_var_epochs)
        for e in members:
            out_path = out_dir / f"{e.name}_predmask.fits"
            if out_path.exists() and not overwrite:
                raise FileExistsError(f"{out_path} exists; pass --overwrite")
            probs = predict_probs(model, e.image, median, e.valid, patch, overlap, batch_size, dev, tta, e.sw, sw_median)
            binary = {n: probs[c] > thr[n] for c, n in enumerate(names)}
            dropped = {}
            if scatter is not None:
                for n in variability_masks:
                    binary[n], dropped[n] = drop_variable_regions(binary[n], scatter, variability_cut)
            meta = {"checkpoint": checkpoint, "model_epoch": ckpt.get("epoch", -1), "field_epochs": len(members),
                    "tta": tta, "variability_cut": variability_cut if scatter is not None else 0.0,
                    "variability_masks": list(variability_masks) if scatter is not None else [], "dropped": dropped}
            write_fits(out_path, e, probs, binary, thr, names, meta, with_probs)
            res = {"epoch": e.name, "field": field, "output": str(out_path),
                   "masked_fraction": {n: float(binary[n][e.valid].mean()) for n in names},
                   "variable_regions_removed": dropped}
            if e.truth is not None:
                res["score"] = {n: score(binary[n], e.truth[n], e.valid) for n in names}
            results.append(res)
            log.info("%s -> %s", e.name, out_path)
        del median, sw_median, scatter
    return results


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", help="trained model, e.g. runs/<run>/best.pt")
    p.add_argument("inputs", nargs="+", help="i2d files or directories of *_i2d.fits")
    p.add_argument("--out", default="predictions", help="output directory (default: predictions)")
    p.add_argument("--masks", help="directory of hand-made mask files: applies their LOWCOV_MASK and scores predictions")
    p.add_argument("--threshold", action="append", metavar="[MASK=]P",
                   help="probability threshold, for all masks (0.4) or one (PSF_MASK=0.3); repeatable. Default: the checkpoint's")
    p.add_argument("--overlap", type=int, default=64, help="tile overlap in pixels (default: 64)")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--tta", action="store_true", help="average over 8 rotations/flips (8x slower, usually smoother)")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-probs", action="store_true", help="omit the PROB_* float extensions (smaller files)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--per-epoch", action="store_true",
                   help="treat each epoch as its own field (no time-series median); for models trained on single epochs")
    p.add_argument("--variability-cut", type=float, default=2.0,
                   help="remove galaxy-mask regions changing more than this times the field background between epochs "
                        "(default: 2.0; 0 disables)")
    p.add_argument("--variability-mask", action="append", metavar="MASK",
                   help="mask to filter by variability (repeatable; default: CV_MASK)")
    p.add_argument("--min-var-epochs", type=int, default=5, help="fewest epochs for the variability filter (default: 5)")
    p.add_argument("--sw", action="append", metavar="PATH",
                   help="SW mosaics registered onto the LW grids (python -m starscreen.register); "
                        "required by models trained with SW channels (repeatable)")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    results = predict(args.checkpoint, args.inputs, args.out, args.masks, args.threshold, args.overlap,
                      args.batch_size, args.tta, args.device, not args.no_probs, args.overwrite, args.per_epoch,
                      args.variability_cut, tuple(args.variability_mask or ["CV_MASK"]), args.min_var_epochs, args.sw)
    for r in results:
        frac = ", ".join(f"{n.removesuffix('_MASK')} {f:.2%}" for n, f in r["masked_fraction"].items())
        print(f"\n{r['epoch']} ({r['field']}) -> {r['output']}\n  masked: {frac}")
        if r["variable_regions_removed"]:
            print("  removed as variable: " + ", ".join(f"{n} {k} regions" for n, k in r["variable_regions_removed"].items()))
        for n, s in r.get("score", {}).items():
            f1 = "n/a" if math.isnan(s["f1"]) else f"{s['f1']:.3f}"
            print(f"  vs hand mask {n}: F1 {f1}  P {s['precision']:.3f}  R {s['recall']:.3f}")


if __name__ == "__main__":
    main()
