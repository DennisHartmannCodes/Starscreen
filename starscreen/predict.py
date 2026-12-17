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

from .data import _celestial_wcs, check_same_grid, epoch_key, field_id, robust_asinh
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
    return Epoch(epoch_key(path) or path.stem.removesuffix("_i2d"), path, header, image, valid, truth, lowcov_from)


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
        xs = np.stack([make_input(image[y : y + ph, x : x + pw], median[y : y + ph, x : x + pw], valid[y : y + ph, x : x + pw])[0] for y, x in batch])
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
    ph["LOWCOV"] = epoch.lowcov_from or "none"
    for i, n in enumerate(names):
        ph[f"THRESH{i + 1}"] = (thresholds[n], f"{n} probability threshold")
    for k in ("CRVAL1", "CRVAL2"):
        ph[k] = epoch.header[k]

    hdus = [primary]
    for c, n in enumerate(names):
        hdus.append(fits.ImageHDU((probs[c] > thresholds[n]).astype(np.uint8), header=wcs_header, name=n))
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
) -> list[dict]:
    """Predict every epoch in ``inputs`` and write one FITS each. Returns per-epoch results.

    ``per_epoch`` treats each epoch as its own field (median = image, difference = 0).
    Use it for models trained on single-epoch fields, which never saw a real
    difference channel.
    """
    dev = pick_device(device)
    model, ckpt = load_model(checkpoint, dev)
    names, stretch = ckpt["target_masks"], ckpt["stretch"]
    patch = ckpt["config"]["patch_size"]
    thr = parse_thresholds(thresholds, names, ckpt["config"].get("threshold", 0.5))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    masks = _mask_files(mask_dir)

    paths = find_inputs(inputs)
    log.info("%d i2d mosaic(s); model %s (epoch %s) on %s", len(paths), checkpoint, ckpt.get("epoch"), dev)
    epochs = [load_epoch(p, stretch, masks.get(epoch_key(p) or ""), names) for p in paths]
    results = []
    groups = {e.name: [e] for e in epochs} if per_epoch else group_fields(epochs)
    for field, members in groups.items():
        if len(members) == 1 and not per_epoch:
            log.warning("Field %s: only one epoch given, so the difference channel is zero. "
                        "Pass every epoch of the field together.", field)
        median = field_median([e.image for e in members])
        for e in members:
            out_path = out_dir / f"{e.name}_predmask.fits"
            if out_path.exists() and not overwrite:
                raise FileExistsError(f"{out_path} exists; pass --overwrite")
            probs = predict_probs(model, e.image, median, e.valid, patch, overlap, batch_size, dev, tta)
            meta = {"checkpoint": checkpoint, "model_epoch": ckpt.get("epoch", -1), "field_epochs": len(members), "tta": tta}
            write_fits(out_path, e, probs, thr, names, meta, with_probs)
            res = {"epoch": e.name, "field": field, "output": str(out_path),
                   "masked_fraction": {n: float((probs[c] > thr[n])[e.valid].mean()) for c, n in enumerate(names)}}
            if e.truth is not None:
                res["score"] = {n: score(probs[c] > thr[n], e.truth[n], e.valid) for c, n in enumerate(names)}
            results.append(res)
            log.info("%s -> %s", e.name, out_path)
        del median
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
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    results = predict(args.checkpoint, args.inputs, args.out, args.masks, args.threshold, args.overlap,
                      args.batch_size, args.tta, args.device, not args.no_probs, args.overwrite, args.per_epoch)
    for r in results:
        frac = ", ".join(f"{n.removesuffix('_MASK')} {f:.2%}" for n, f in r["masked_fraction"].items())
        print(f"\n{r['epoch']} ({r['field']}) -> {r['output']}\n  masked: {frac}")
        for n, s in r.get("score", {}).items():
            f1 = "n/a" if math.isnan(s["f1"]) else f"{s['f1']:.3f}"
            print(f"  vs hand mask {n}: F1 {f1}  P {s['precision']:.3f}  R {s['recall']:.3f}")


if __name__ == "__main__":
    main()
