"""Register short-wavelength mosaics onto their long-wavelength partner's pixel grid.

NIRCam takes the short- and long-wavelength images at the same time, so the same
stars appear in both. The SW mosaic's WCS can be off by hundreds of mas relative
to the LW mosaic the masks were drawn on, so its WCS is only used as a first
guess: stars are matched between the two images, an affine map (shift, rotation,
scale) is fitted with outlier rejection, and the SW image is resampled through it
onto the LW grid (each LW pixel averages the SW image at four sub-pixel points,
which for 2x finer SW pixels is their area average).

    uv run python -m starscreen.register --lw ~/Downloads --sw "~/Desktop/Mab quarantine" --out data/sw

Pairs are found by visit and module: mosaic_<visit>_<LW filter>_mod<M>_pixscale<N>_i2d.fits
with mosaic_<visit>_<SW filter>_mod<M>_pixscale<K>_i2d.fits. Output, on the LW grid:
<out>/mosaic_<visit>_<SW filter>_mod<M>_pixscale<N>_i2d.fits with a SCI extension
(the LW SCI header's WCS) and the fit quality in the primary header.
"""

from __future__ import annotations

import argparse
import logging
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS, FITSFixedWarning
from photutils.centroids import centroid_2dg
from photutils.detection import DAOStarFinder
from scipy import ndimage

log = logging.getLogger(__name__)

_NAME_RE = re.compile(r"^mosaic_(\d+)_([A-Za-z0-9]+)_mod([A-Za-z]+)_pixscale(\d+)_i2d\.fits$")

MIN_STARS = 20
MAX_RMS_MAS = 10.0


@dataclass
class Registration:
    coef: np.ndarray  # (3, 2): [x_lw, y_lw, 1] @ coef = [x_sw, y_sw]
    n_matched: int
    n_used: int
    rms_mas: float
    wcs_rms_mas: float  # what the WCS alone would have given


def _wcs(header) -> WCS:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FITSFixedWarning)
        return WCS(header, naxis=2)


def _centroid(data, x, y, r):
    xi, yi = int(round(float(x))), int(round(float(y)))
    cut = data[yi - r : yi + r + 1, xi - r : xi + r + 1]
    if cut.shape != (2 * r + 1, 2 * r + 1) or not np.isfinite(cut).all():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cx, cy = centroid_2dg(cut - np.median(cut))
    if not (0 <= cx <= 2 * r and 0 <= cy <= 2 * r):
        return None
    return xi - r + cx, yi - r + cy


def _fit_affine(src: np.ndarray, dst: np.ndarray, n_iter: int = 6, clip: float = 3.0):
    """Least-squares affine src -> dst with iterative sigma clipping. Returns (coef, keep, residuals)."""
    keep = np.ones(len(src), bool)
    for _ in range(n_iter):
        A = np.c_[src[keep], np.ones(keep.sum())]
        coef, *_ = np.linalg.lstsq(A, dst[keep], rcond=None)
        r = np.hypot(*(np.c_[src, np.ones(len(src))] @ coef - dst).T)
        new = r < clip * 1.4826 * np.median(r[keep]) + 1e-9
        if (new == keep).all():
            break
        keep = new
    return coef, keep, r


def register(lw: np.ndarray, lw_header, sw: np.ndarray, sw_header, snr: float = 20.0,
             search_arcsec: float = 0.6, max_stars: int = 3000) -> Registration:
    """Fit the map from LW pixels to SW pixels using stars found in both images."""
    w_lw, w_sw = _wcs(lw_header), _wcs(sw_header)
    lw_scale = np.sqrt(abs(np.linalg.det(w_lw.pixel_scale_matrix))) * 3.6e6  # mas / px
    sw_scale = np.sqrt(abs(np.linalg.det(w_sw.pixel_scale_matrix))) * 3.6e6

    finite = lw[np.isfinite(lw)]
    _, med, std = sigma_clipped_stats(finite[:: max(1, finite.size // 2_000_000)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stars = DAOStarFinder(fwhm=2.5, threshold=snr * std)(np.nan_to_num(lw - med))
    if stars is None or len(stars) < MIN_STARS:
        raise ValueError(f"Only {0 if stars is None else len(stars)} stars found in the LW image")
    stars = stars[(stars["peak"] < np.nanpercentile(lw, 99.99)) & (stars["sharpness"] > 0.4)]
    stars.sort("flux", reverse=True)
    stars = stars[:max_stars]

    r_lw = 4
    r_sw = max(3, int(round(r_lw * lw_scale / sw_scale)))
    search = max(r_sw + 2, int(round(search_arcsec * 1000 / sw_scale)))
    P_lw, P_sw, P_wcs = [], [], []
    for s in stars:
        a = _centroid(lw, s["x_centroid"], s["y_centroid"], r_lw)
        if a is None:
            continue
        xg, yg = (float(v) for v in w_sw.all_world2pix(*w_lw.all_pix2world(a[0], a[1], 0), 0))
        xi, yi = int(round(xg)), int(round(yg))
        box = sw[yi - search : yi + search + 1, xi - search : xi + search + 1]
        if box.shape != (2 * search + 1, 2 * search + 1) or not np.isfinite(box).all():
            continue
        py, px = np.unravel_index(np.argmax(box), box.shape)
        b = _centroid(sw, xi - search + px, yi - search + py, r_sw)
        if b is None:
            continue
        P_lw.append(a)
        P_sw.append(b)
        P_wcs.append((xg, yg))
    if len(P_lw) < MIN_STARS:
        raise ValueError(f"Only {len(P_lw)} stars matched between LW and SW (need {MIN_STARS})")
    P_lw, P_sw, P_wcs = np.array(P_lw), np.array(P_sw), np.array(P_wcs)

    # First pass on the brightest-peak matches, then re-centroid at the predicted positions and refit:
    # in crowded fields the first-pass peak can be a neighbour.
    coef, keep, _ = _fit_affine(P_lw, P_sw)
    pred = np.c_[P_lw, np.ones(len(P_lw))] @ coef
    refined = [(_centroid(sw, x, y, r_sw)) for x, y in pred]
    ok = np.array([r is not None for r in refined])
    P_lw, P_wcs = P_lw[ok], P_wcs[ok]
    P_sw = np.array([r for r in refined if r is not None])
    coef, keep, res = _fit_affine(P_lw, P_sw)
    if keep.sum() < MIN_STARS:
        raise ValueError(f"Only {keep.sum()} stars left after outlier rejection")
    rms = float(np.sqrt(np.mean(res[keep] ** 2)) * sw_scale)
    wcs_rms = float(np.sqrt(np.mean(np.sum((P_wcs[keep] - P_sw[keep]) ** 2, 1))) * sw_scale)
    return Registration(coef, len(P_lw), int(keep.sum()), rms, wcs_rms)


def resample(sw: np.ndarray, coef: np.ndarray, shape: tuple[int, int], rows: int = 512) -> np.ndarray:
    """SW image on the LW grid: each LW pixel averages the SW image (bilinear) at 4 sub-pixel points.

    NaN where less than half of that footprint has SW data (detector gaps, edges).
    """
    H, W = shape
    finite = np.isfinite(sw)
    data = np.where(finite, sw, 0.0).astype(np.float64)
    weight = finite.astype(np.float64)
    out = np.full(shape, np.nan, np.float32)
    subs = [(-0.25, -0.25), (-0.25, 0.25), (0.25, -0.25), (0.25, 0.25)]
    xs = np.arange(W, dtype=np.float64)
    for r0 in range(0, H, rows):
        ys = np.arange(r0, min(r0 + rows, H), dtype=np.float64)
        X, Y = np.meshgrid(xs, ys)
        acc = np.zeros(X.shape)
        wacc = np.zeros(X.shape)
        for dx, dy in subs:
            xl, yl = X + dx, Y + dy
            xsw = coef[0, 0] * xl + coef[1, 0] * yl + coef[2, 0]
            ysw = coef[0, 1] * xl + coef[1, 1] * yl + coef[2, 1]
            acc += ndimage.map_coordinates(data, [ysw, xsw], order=1, mode="constant", cval=0.0)
            wacc += ndimage.map_coordinates(weight, [ysw, xsw], order=1, mode="constant", cval=0.0)
        block = np.where(wacc >= 2.0, acc / np.maximum(wacc, 1e-12), np.nan)
        out[r0 : r0 + len(ys)] = block
    return out


def find_pairs(lw_inputs: list[str | Path], sw_inputs: list[str | Path], lw_filter: str, sw_filter: str):
    """(lw_path, sw_path, output name) for every LW mosaic with a SW partner of the same visit and module."""
    def scan(inputs):
        out = []
        for p in map(lambda s: Path(s).expanduser(), inputs):
            out.extend(sorted(p.rglob("*_i2d.fits")) if p.is_dir() else [p])
        return out

    sw_by = {}
    for p in scan(sw_inputs):
        m = _NAME_RE.match(p.name)
        if m and m.group(2).upper() == sw_filter.upper():
            sw_by.setdefault((m.group(1), m.group(3)), []).append(p)
    pairs, missing = [], []
    for p in scan(lw_inputs):
        m = _NAME_RE.match(p.name)
        if not (m and m.group(2).upper() == lw_filter.upper()):
            continue
        cands = sw_by.get((m.group(1), m.group(3)), [])
        if not cands:
            missing.append(p.name)
            continue
        if len(cands) > 1:
            raise ValueError(f"Several {sw_filter} mosaics for {p.name}: {[c.name for c in cands]}")
        name = f"mosaic_{m.group(1)}_{sw_filter}_mod{m.group(3)}_pixscale{m.group(4)}_i2d.fits"
        pairs.append((p, cands[0], name))
    return pairs, missing


def register_file(lw_path: Path, sw_path: Path, out_path: Path) -> Registration:
    with fits.open(lw_path) as h:
        lw = h["SCI"].data.astype(np.float64)
        lw_header = h["SCI"].header.copy()
    with fits.open(sw_path) as h:
        sw = h["SCI"].data.astype(np.float64)
        sw_header = h["SCI"].header.copy()
        sw_primary = h[0].header
    reg = register(lw, lw_header, sw, sw_header)
    if reg.rms_mas > MAX_RMS_MAS:
        raise ValueError(f"{sw_path.name}: registration residual {reg.rms_mas:.1f} mas exceeds {MAX_RMS_MAS} mas")
    image = resample(sw, reg.coef, lw.shape)

    primary = fits.PrimaryHDU()
    ph = primary.header
    ph["ORIGIN"] = ("starscreen.register", "SW mosaic registered onto LW grid")
    for k in ("FILTER", "PUPIL", "MODULE", "VISIT_ID", "DATE-OBS", "CAL_VER"):
        if k in sw_primary:
            ph[k] = sw_primary[k]
    ph["SWSRC"] = str(sw_path)
    ph["LWGRID"] = str(lw_path)
    ph["REGNSTAR"] = (reg.n_used, "stars used in the affine fit")
    ph["REGRMS"] = (round(reg.rms_mas, 3), "[mas] fit residual RMS")
    ph["WCSRMS"] = (round(reg.wcs_rms_mas, 3), "[mas] residual RMS using the SW WCS alone")
    sci = fits.ImageHDU(image, header=lw_header, name="SCI")
    fits.HDUList([primary, sci]).writeto(out_path, overwrite=True)
    return reg


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lw", required=True, action="append", help="LW i2d files or directories (repeatable)")
    p.add_argument("--sw", required=True, action="append", help="SW i2d files or directories (repeatable)")
    p.add_argument("--out", default="data/sw", help="output directory (default: data/sw)")
    p.add_argument("--lw-filter", default="F444W")
    p.add_argument("--sw-filter", default="F200W")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs, missing = find_pairs(args.lw, args.sw, args.lw_filter, args.sw_filter)
    for name in missing:
        log.warning("No %s partner for %s", args.sw_filter, name)
    failed = []
    for lw_path, sw_path, name in pairs:
        target = out / name
        if target.exists() and not args.overwrite:
            log.info("%s exists, skipped", name)
            continue
        try:
            reg = register_file(lw_path, sw_path, target)
        except ValueError as e:
            log.error("%s: %s", name, e)
            failed.append(name)
            continue
        log.info("%s: %d stars, residual %.1f mas (WCS alone: %.0f mas)", name, reg.n_used, reg.rms_mas, reg.wcs_rms_mas)
    print(f"\n{len(pairs) - len(failed)} registered, {len(failed)} failed, {len(missing)} without a partner -> {out}")


if __name__ == "__main__":
    main()
