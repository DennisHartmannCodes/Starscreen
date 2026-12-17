"""PyTorch datasets and leave-one-field-out splits over a prepared cache.

Every sample is a tuple ``(x, y, valid)``:

- ``x``     float32 (4, P, P): normalized image, field median, image - median,
            valid flag. Invalid pixels are 0 in every channel. Caches built with
            short-wavelength data add 4 more (8, P, P): the same for the SW image,
            with its own valid flag (SW has detector gaps).
- ``y``     float32 (C, P, P): one binary channel per target mask (multi-label).
- ``valid`` float32 (1, P, P): 1 where the loss should be computed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .data import load_manifest

log = logging.getLogger(__name__)


@dataclass
class Fold:
    test_field: str
    train_keys: list[str]
    test_keys: list[str]


def leave_one_field_out(cache_dir: str | Path) -> list[Fold]:
    """One fold per field: train on every epoch of the other fields, test on all of its epochs.

    Splitting by epoch instead would leak: epochs of one field share the same
    stars and dust, so the test score would not reflect performance on a new field.
    """
    fields = load_manifest(cache_dir)["fields"]
    if len(fields) < 2:
        log.warning("Only %d field(s) in the cache; leave-one-field-out needs at least 2", len(fields))
        return []
    return [
        Fold(f, [k for g, ks in fields.items() if g != f for k in ks], list(keys))
        for f, keys in fields.items()
    ]


N_LW = 4  # LW channels come first; any after them are SW


def _channels(img, med, valid):
    img = np.asarray(img, dtype=np.float32)
    med = np.asarray(med, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(img) & np.isfinite(med)
    x = np.stack([img, med, img - med, valid.astype(np.float32)])
    x[:3, ~valid] = 0.0
    return x, valid


def make_input(image: np.ndarray, median: np.ndarray, valid: np.ndarray,
               sw: np.ndarray | None = None, sw_median: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Network input (4 or 8, H, W) from normalized image, field median and valid flag (and SW).

    Shared by training and prediction so both see identical inputs.
    Returns the input and the final LW valid mask (also requires finite values);
    the loss uses the LW mask, SW gaps only zero the SW channels.
    """
    x, valid = _channels(image, median, valid)
    if sw is None:
        return x, valid
    xs, _ = _channels(sw, sw_median, valid)
    return np.concatenate([x, xs]), valid


class _CacheReader:
    """Lazily memory-maps cache arrays. Opened per process, so it is safe with DataLoader workers."""

    def __init__(self, cache_dir: str | Path, keys: list[str]):
        self.cache_dir = Path(cache_dir)
        manifest = load_manifest(cache_dir)
        by_key = {e["key"]: e for e in manifest["epochs"]}
        unknown = [k for k in keys if k not in by_key]
        if unknown:
            raise KeyError(f"Epochs not in cache: {unknown}")
        self.records = [by_key[k] for k in keys]
        self.target_masks = manifest["target_masks"]
        self.has_sw = "sw_image" in manifest["input_channels"]
        self._open: dict[str, dict] = {}

    def __getstate__(self):
        return {**self.__dict__, "_open": {}}

    def arrays(self, i: int) -> dict:
        rec = self.records[i]
        key = rec["key"]
        if key not in self._open:
            ep = self.cache_dir / "epochs" / key
            pos = np.load(f"{ep}.pos.npz")
            self._open[key] = {
                "image": np.load(f"{ep}.image.npy", mmap_mode="r"),
                "valid": np.load(f"{ep}.valid.npy", mmap_mode="r"),
                "target": np.load(f"{ep}.target.npy", mmap_mode="r"),
                "median": np.load(self.cache_dir / "fields" / f"{rec['field']}.median.npy", mmap_mode="r"),
                "pos": [pos[n] for n in self.target_masks],
                "bright": pos["_BRIGHT"],
                "dust": pos["_DUST"],
            }
            if self.has_sw:
                self._open[key]["sw"] = np.load(f"{ep}.sw.npy", mmap_mode="r")
                self._open[key]["sw_median"] = np.load(
                    self.cache_dir / "fields" / f"{rec['field']}.sw_median.npy", mmap_mode="r")
        return self._open[key]

    def sample(self, i: int, y0: int, x0: int, size: int):
        a = self.arrays(i)
        sl = (slice(y0, y0 + size), slice(x0, x0 + size))
        sw = (a["sw"][sl], a["sw_median"][sl]) if self.has_sw else (None, None)
        x, valid = make_input(a["image"][sl], a["median"][sl], a["valid"][sl], *sw)
        y = a["target"][(slice(None), *sl)].astype(np.float32)
        return x, y, valid[None].astype(np.float32)


def _start(center: int, size: int, lo: int, hi: int, rng: np.random.Generator) -> int:
    """Patch origin in [lo, hi] placing ``center`` at a random spot in the patch's central 80%."""
    offset = int(rng.integers(size // 10, size - size // 10))
    return int(np.clip(center - offset, lo, hi))


def _uniform_start(lo: int, hi: int, size: int, olo: int, ohi: int, rng: np.random.Generator) -> int:
    """Uniform patch origin in [olo, ohi] whose centre lies in [lo, hi) where possible."""
    a = int(np.clip(lo - size // 2, olo, ohi))
    b = int(np.clip(hi - size // 2, olo, ohi))
    return int(rng.integers(a, max(a, b) + 1))


def row_band(h: int, size: int, row_range: tuple[float, float] | None) -> tuple[int, int]:
    """Pixel rows [r0, r1) covered by ``row_range`` (fractions of the image height)."""
    if row_range is None:
        return 0, h
    f0, f1 = row_range
    if not 0 <= f0 < f1 <= 1:
        raise ValueError(f"row_range must satisfy 0 <= start < stop <= 1, got {row_range}")
    r0, r1 = round(f0 * h), round(f1 * h)
    if r1 - r0 < size:
        raise ValueError(f"row band {r0}:{r1} of a {h}-row image is narrower than patch_size={size}")
    return r0, r1


class PatchDataset(Dataset):
    """Random training patches, steered towards the hard and rare cases.

    Each patch is centred (with jitter) on a pixel drawn from one of:

    - ``pos_fraction``: a positive pixel of a uniformly chosen target mask, so rare
      masks (OUTLIER_MASK, ~0.02% of pixels) are seen as often as common ones;
    - ``bright_fraction``: a bright star's mask region (connected PSF/OFFMASK area
      of at least ``data.BRIGHT_MIN_AREA`` pixels), so long spikes are seen often;
    - ``dust_fraction``: a hard negative, i.e. bright smooth emission well away from
      any mask (mostly dust), so extended emission is not masked by default;
    - otherwise, anywhere in the valid footprint.

    A category with no pixels falls back to the footprint. Patches with less than
    ``min_valid`` valid pixels are redrawn.

    ``row_range=(f0, f1)`` keeps every patch entirely inside that band of rows
    (fractions of the image height). It allows a spatial train/validation split
    when there are too few fields to hold one out.

    With SW channels in the cache, ``sw_dropout`` is the chance a patch loses all
    of them and ``sw_gap`` the chance it loses them in one strip 16-96 px wide, at most
    half the patch (as in a detector gap). Dropped SW pixels look like missing SW data
    (all four channels 0), so the model learns to fall back on LW alone instead
    of relying on SW, and has seen SW gaps before meeting them in new mosaics.

    Sampling is deterministic given ``seed``, the index and the epoch number:
    call :meth:`set_epoch` before each training epoch to get fresh patches.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        keys: list[str],
        patch_size: int = 256,
        length: int = 2000,
        pos_fraction: float = 0.4,
        min_valid: float = 0.3,
        augment: bool = True,
        seed: int = 0,
        row_range: tuple[float, float] | None = None,
        bright_fraction: float = 0.15,
        dust_fraction: float = 0.15,
        sw_dropout: float = 0.0,
        sw_gap: float = 0.0,
    ):
        if not (0 <= sw_dropout <= 1 and 0 <= sw_gap <= 1):
            raise ValueError(f"sw_dropout and sw_gap must be between 0 and 1, got {sw_dropout}, {sw_gap}")
        fractions = (pos_fraction, bright_fraction, dust_fraction)
        if min(fractions) < 0 or sum(fractions) > 1:
            raise ValueError(f"Sampling fractions must be >= 0 and sum to at most 1, got {fractions}")
        self.reader = _CacheReader(cache_dir, keys)
        self.patch_size = patch_size
        self.length = length
        self.pos_fraction = pos_fraction
        self.bright_fraction = bright_fraction
        self.dust_fraction = dust_fraction
        self.min_valid = min_valid
        self.sw_dropout = sw_dropout if self.reader.has_sw else 0.0
        self.sw_gap = sw_gap if self.reader.has_sw else 0.0
        self.augment = augment
        self.seed = seed
        self.epoch = 0
        self.bands = []
        for r in self.reader.records:
            h, w = r["shape"]
            if h < patch_size or w < patch_size:
                raise ValueError(f"{r['key']} ({h}x{w}) is smaller than patch_size={patch_size}")
            self.bands.append(row_band(h, patch_size, row_range))
        self._coords: dict[tuple[int, str], list[np.ndarray]] = {}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.length

    def _in_band(self, i: int, kind: str) -> list[np.ndarray]:
        """Sampling coords of one kind ("pos", "bright", "dust") inside the row band; empty arrays dropped."""
        if (i, kind) not in self._coords:
            r0, r1 = self.bands[i]
            a = self.reader.arrays(i)[kind]
            arrays = a if kind == "pos" else [a]
            self._coords[(i, kind)] = [p[(p[:, 0] >= r0) & (p[:, 0] < r1)] for p in arrays]
            self._coords[(i, kind)] = [p for p in self._coords[(i, kind)] if len(p)]
        return self._coords[(i, kind)]

    def _origin(self, i: int, rng: np.random.Generator) -> tuple[int, int]:
        rec, P = self.reader.records[i], self.patch_size
        h, w = rec["shape"]
        r0, r1 = self.bands[i]
        ylo, yhi = r0, r1 - P
        u = rng.random()
        kind = ("pos" if u < self.pos_fraction
                else "bright" if u < self.pos_fraction + self.bright_fraction
                else "dust" if u < self.pos_fraction + self.bright_fraction + self.dust_fraction
                else None)
        if kind is not None:
            groups = self._in_band(i, kind)
            if groups:
                coords = groups[rng.integers(len(groups))]
                cy, cx = coords[rng.integers(len(coords))]
                return _start(cy, P, ylo, yhi, rng), _start(cx, P, 0, w - P, rng)
        b0, b1, c0, c1 = rec["valid_bbox"]
        return _uniform_start(b0, b1, P, ylo, yhi, rng), _uniform_start(c0, c1, P, 0, w - P, rng)

    def __getitem__(self, index: int):
        rng = np.random.default_rng([self.seed, self.epoch, index])
        for _ in range(30):
            i = int(rng.integers(len(self.reader.records)))
            y0, x0 = self._origin(i, rng)
            x, y, valid = self.reader.sample(i, y0, x0, self.patch_size)
            if valid.mean() >= self.min_valid:
                break
        if self.sw_dropout or self.sw_gap:
            x = x.copy()
            if rng.random() < self.sw_dropout:
                x[N_LW:] = 0.0
            elif rng.random() < self.sw_gap:
                width = min(int(rng.integers(16, 97)), x.shape[2] // 2)  # a gap, never the whole patch
                c0 = int(rng.integers(0, max(1, x.shape[2] - width + 1)))
                x[N_LW:, :, c0 : c0 + width] = 0.0
        if self.augment:
            k = int(rng.integers(4))
            x, y, valid = (np.rot90(a, k, axes=(1, 2)) for a in (x, y, valid))
            if rng.random() < 0.5:
                x, y, valid = (a[:, :, ::-1] for a in (x, y, valid))
        return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in (x, y, valid))


class TileDataset(Dataset):
    """Every tile of a regular grid over the given epochs: unbiased evaluation.

    Unlike :class:`PatchDataset` it does not oversample masks, so metrics on it
    reflect the real class balance. ``row_range`` works as in PatchDataset.
    ``self.tiles[i]`` is ``(key, y0, x0)``.
    """

    def __init__(
        self,
        cache_dir: str | Path,
        keys: list[str],
        patch_size: int = 256,
        stride: int | None = None,
        row_range: tuple[float, float] | None = None,
    ):
        self.reader = _CacheReader(cache_dir, keys)
        self.patch_size = patch_size
        stride = stride or patch_size
        self.tiles: list[tuple[str, int, int]] = []
        self._index: list[tuple[int, int, int]] = []
        for i, rec in enumerate(self.reader.records):
            h, w = rec["shape"]
            r0, r1 = row_band(h, patch_size, row_range)
            b0, b1, c0, c1 = rec["valid_bbox"]
            y_start, y_stop = max(r0, b0), min(r1, b1)
            if y_stop <= y_start:
                continue
            ys = sorted({min(y, r1 - patch_size) for y in range(y_start, y_stop, stride)})
            xs = sorted({min(x, w - patch_size) for x in range(max(0, c0), max(c0 + 1, c1), stride)})
            valid = self.reader.arrays(i)["valid"]
            for y0 in ys:
                for x0 in xs:
                    if valid[y0 : y0 + patch_size, x0 : x0 + patch_size].any():
                        self.tiles.append((rec["key"], y0, x0))
                        self._index.append((i, y0, x0))
        self.reader._open.clear()  # do not carry open memmaps into worker processes

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int):
        i, y0, x0 = self._index[index]
        return tuple(torch.from_numpy(a) for a in self.reader.sample(i, y0, x0, self.patch_size))


def pos_weight(cache_dir: str | Path, keys: list[str], cap: float = 50.0) -> torch.Tensor:
    """Per-channel negative/positive ratio over ``keys``, capped, for BCE ``pos_weight``.

    These are true pixel ratios; :class:`PatchDataset` oversamples positives,
    so the effective imbalance seen in training is lower. Treat as an upper bound.
    """
    manifest = load_manifest(cache_dir)
    recs = [e for e in manifest["epochs"] if e["key"] in set(keys)]
    n_valid = sum(r["n_valid"] for r in recs)
    ratios = []
    for name in manifest["target_masks"]:
        pos = sum(r["positives"][name] for r in recs)
        ratios.append(min(cap, (n_valid - pos) / max(pos, 1)))
    return torch.tensor(ratios, dtype=torch.float32)
