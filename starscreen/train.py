"""Train the U-Net on a prepared cache.

Hold out one whole field (the honest test once there are several fields):

    uv run python -m starscreen.train --test-field ra349.009_dec+58.350

Every field in turn, plus a summary across folds:

    uv run python -m starscreen.train --all-folds

With only one field, validate on the bottom 20% of the rows instead
(train patches never touch those rows, but it is still the same field, so the
score is optimistic for new fields):

    uv run python -m starscreen.train --holdout-rows 0.2

Each run writes <out>/<run name>/{best.pt,last.pt,metrics.jsonl}.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import load_manifest
from .dataset import PatchDataset, TileDataset, pos_weight
from .losses import masked_bce_dice
from .model import UNet

log = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    cache: str = "data/cache"
    out: str = "runs"
    test_field: str | None = None
    holdout_rows: float | None = None  # validate on the last this fraction of rows, train on the rest
    epochs: int = 40
    steps_per_epoch: int = 200
    batch_size: int = 8
    patch_size: int = 384  # long enough to hold a good stretch of a bright star's spikes
    lr: float = 1e-3
    weight_decay: float = 1e-4
    base: int = 32
    depth: int = 4
    pos_fraction: float = 0.4  # patch centred on a masked pixel (mask chosen uniformly)
    bright_fraction: float = 0.15  # ... on a bright star's mask region
    dust_fraction: float = 0.15  # ... on unmasked bright extended emission (hard negatives)
    sw_dropout: float = 0.3  # chance a patch loses its SW channels (caches with SW only)
    sw_gap: float = 0.3  # chance it loses them in one strip, like a detector gap
    pos_weight_cap: float = 10.0  # 0 disables BCE pos_weight
    dice_weight: float = 1.0
    threshold: float = 0.5
    val_every: int = 1
    workers: int = 2
    device: str = "auto"
    seed: int = 0


@dataclass
class Split:
    name: str
    train_keys: list[str]
    val_keys: list[str]
    train_rows: tuple[float, float] | None = None
    val_rows: tuple[float, float] | None = None


def resolve_split(cfg: TrainConfig, manifest: dict) -> Split:
    fields = manifest["fields"]
    if cfg.test_field is not None and cfg.holdout_rows is not None:
        raise ValueError("Give either test_field or holdout_rows, not both")
    if cfg.test_field is not None:
        if cfg.test_field not in fields:
            raise ValueError(f"Unknown field {cfg.test_field!r}; fields in cache: {sorted(fields)}")
        train = [k for f, ks in fields.items() if f != cfg.test_field for k in ks]
        if not train:
            raise ValueError("Holding out the only field leaves nothing to train on; use holdout_rows")
        return Split(f"field-{cfg.test_field}", train, list(fields[cfg.test_field]))
    if cfg.holdout_rows is not None:
        if not 0 < cfg.holdout_rows < 1:
            raise ValueError("holdout_rows must be between 0 and 1")
        cut = 1 - cfg.holdout_rows
        keys = [k for ks in fields.values() for k in ks]
        return Split(f"rows-{cut:.2f}", keys, keys, (0.0, cut), (cut, 1.0))
    raise ValueError("Choose a validation split: test_field, holdout_rows, or --all-folds")


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def evaluate(model, loader, device, names, pos_w=None, dice_weight=1.0, threshold=0.5) -> dict:
    """Loss and per-mask precision / recall / F1 / IoU over all valid pixels."""
    model.eval()
    C = len(names)
    tp, fp, fn = (torch.zeros(C, dtype=torch.float64) for _ in range(3))
    loss_sum, n = 0.0, 0
    for x, y, v in loader:
        x, y, v = x.to(device), y.to(device), v.to(device)
        logits = model(x)
        loss_sum += masked_bce_dice(logits, y, v, pos_w, dice_weight).item() * len(x)
        n += len(x)
        pred, t, m = torch.sigmoid(logits) > threshold, y.bool(), v.bool()
        tp += (pred & t & m).sum((0, 2, 3)).cpu().double()
        fp += (pred & ~t & m).sum((0, 2, 3)).cpu().double()
        fn += (~pred & t & m).sum((0, 2, 3)).cpu().double()

    def ratio(a, b):
        return float(a / b) if b > 0 else float("nan")

    out = {"loss": loss_sum / max(n, 1)}
    f1s = []
    for c, name in enumerate(names):
        a, b, d = tp[c].item(), fp[c].item(), fn[c].item()
        # A mask absent from the validation set has no meaningful F1 (only false alarms,
        # visible as precision 0); leave it out of mean_f1 instead of scoring it 0.
        f1 = ratio(2 * a, 2 * a + b + d) if a + d > 0 else float("nan")
        out[name] = {
            "precision": ratio(a, a + b),
            "recall": ratio(a, a + d),
            "f1": f1,
            "iou": ratio(a, a + b + d),
            "positives": int(a + d),
            "false_alarm_pixels": int(b),
        }
        f1s.append(f1)
    out["mean_f1"] = _nanmean(f1s)
    return out


def load_model(path: str | Path, device: str | torch.device = "cpu") -> tuple[UNet, dict]:
    """Rebuild a trained model from a checkpoint. Returns (model in eval mode, checkpoint)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = UNet(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt


def _fmt(metrics: dict, names: list[str]) -> str:
    parts = [f"val {metrics['loss']:.4f}"]
    for n in names:
        m = metrics[n]
        parts.append(f"{n.removesuffix('_MASK')} F1 {m['f1']:.3f} (P {m['precision']:.2f} R {m['recall']:.2f})")
    return " | ".join(parts)


def train(cfg: TrainConfig) -> dict:
    """Train one split. Returns a summary with the best epoch's validation metrics."""
    torch.manual_seed(cfg.seed)
    device = pick_device(cfg.device)
    manifest = load_manifest(cfg.cache)
    names = manifest["target_masks"]
    split = resolve_split(cfg, manifest)
    run_dir = Path(cfg.out) / split.name
    run_dir.mkdir(parents=True, exist_ok=True)
    log.info("Run %s on %s: %d train / %d val epochs", split.name, device, len(split.train_keys), len(split.val_keys))

    train_ds = PatchDataset(
        cfg.cache, split.train_keys, cfg.patch_size, cfg.steps_per_epoch * cfg.batch_size,
        cfg.pos_fraction, seed=cfg.seed, row_range=split.train_rows,
        bright_fraction=cfg.bright_fraction, dust_fraction=cfg.dust_fraction,
        sw_dropout=cfg.sw_dropout, sw_gap=cfg.sw_gap,
    )
    val_ds = TileDataset(cfg.cache, split.val_keys, cfg.patch_size, row_range=split.val_rows)
    if len(val_ds) == 0:
        raise ValueError("Validation split has no tiles with valid pixels")
    loader_kw = dict(num_workers=cfg.workers, pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, **loader_kw)

    model_kwargs = dict(in_channels=len(manifest["input_channels"]), out_channels=len(names), base=cfg.base, depth=cfg.depth)
    model = UNet(**model_kwargs).to(device)
    pos_w = pos_weight(cfg.cache, split.train_keys, cfg.pos_weight_cap).to(device) if cfg.pos_weight_cap > 0 else None
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * cfg.steps_per_epoch, pct_start=0.05)

    meta = {
        "model_kwargs": model_kwargs,
        "config": asdict(cfg),
        "split": asdict(split),
        "target_masks": names,
        "input_channels": manifest["input_channels"],
        "sw_filter": manifest.get("sw_filter"),
        "stretch": manifest["stretch"],
    }
    best, best_epoch, best_metrics = -math.inf, None, None
    metrics_path = run_dir / "metrics.jsonl"
    metrics_path.write_text("")

    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        train_ds.set_epoch(epoch)
        model.train()
        loss_sum = 0.0
        for x, y, v in train_loader:
            x, y, v = x.to(device, non_blocking=True), y.to(device, non_blocking=True), v.to(device, non_blocking=True)
            loss = masked_bce_dice(model(x), y, v, pos_w, cfg.dice_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.item()
        record = {"epoch": epoch, "train_loss": loss_sum / cfg.steps_per_epoch, "lr": sched.get_last_lr()[0]}

        if epoch % cfg.val_every == 0 or epoch == cfg.epochs:
            val = evaluate(model, val_loader, device, names, pos_w, cfg.dice_weight, cfg.threshold)
            record["val"] = val
            score = val["mean_f1"] if not math.isnan(val["mean_f1"]) else -val["loss"]
            if score > best:
                best, best_epoch, best_metrics = score, epoch, val
                torch.save({**meta, "model": model.state_dict(), "epoch": epoch, "val": val}, run_dir / "best.pt")
            log.info("epoch %3d  train %.4f | %s  [%.0fs]", epoch, record["train_loss"], _fmt(val, names), time.time() - t0)
        else:
            log.info("epoch %3d  train %.4f  [%.0fs]", epoch, record["train_loss"], time.time() - t0)
        record["seconds"] = time.time() - t0
        with metrics_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        torch.save({**meta, "model": model.state_dict(), "epoch": epoch}, run_dir / "last.pt")

    summary = {"run": split.name, "best_epoch": best_epoch, "val": best_metrics, "run_dir": str(run_dir)}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def _nanmean(values) -> float:
    values = [v for v in values if not math.isnan(v)]
    return float(np.mean(values)) if values else float("nan")


def train_all_folds(cfg: TrainConfig) -> dict:
    """Leave-one-field-out: one run per field, then mean metrics across folds."""
    fields = sorted(load_manifest(cfg.cache)["fields"])
    if len(fields) < 2:
        raise ValueError(f"--all-folds needs at least 2 fields; the cache has {len(fields)}. Use --holdout-rows.")
    folds = [train(TrainConfig(**{**asdict(cfg), "test_field": f, "holdout_rows": None})) for f in fields]
    names = load_manifest(cfg.cache)["target_masks"]
    mean = {
        n: {k: _nanmean([f["val"][n][k] for f in folds]) for k in ("precision", "recall", "f1", "iou")}
        for n in names
    }
    summary = {"folds": folds, "mean": mean, "mean_f1": _nanmean([f["val"]["mean_f1"] for f in folds])}
    Path(cfg.out).mkdir(parents=True, exist_ok=True)
    (Path(cfg.out) / "cv_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main(argv: list[str] | None = None) -> None:
    d = TrainConfig()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    split = p.add_mutually_exclusive_group(required=True)
    split.add_argument("--test-field", help="field to hold out for validation")
    split.add_argument("--holdout-rows", type=float, help="validate on the last this fraction of each image's rows")
    split.add_argument("--all-folds", action="store_true", help="leave-one-field-out over every field")
    for name, typ in [
        ("cache", str), ("out", str), ("epochs", int), ("steps_per_epoch", int), ("batch_size", int),
        ("patch_size", int), ("lr", float), ("weight_decay", float), ("base", int), ("depth", int),
        ("pos_fraction", float), ("bright_fraction", float), ("dust_fraction", float), ("sw_dropout", float), ("sw_gap", float), ("pos_weight_cap", float), ("dice_weight", float), ("threshold", float),
        ("val_every", int), ("workers", int), ("device", str), ("seed", int),
    ]:
        p.add_argument("--" + name.replace("_", "-"), type=typ, default=getattr(d, name), help=f"default: {getattr(d, name)}")
    args = vars(p.parse_args(argv))
    all_folds = args.pop("all_folds")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    cfg = TrainConfig(**args)
    if all_folds:
        s = train_all_folds(cfg)
        print(f"\nLeave-one-field-out mean F1: {s['mean_f1']:.3f}")
        for n, m in s["mean"].items():
            print(f"  {n}: F1 {m['f1']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  IoU {m['iou']:.3f}")
    else:
        s = train(cfg)
        print(f"\nBest epoch {s['best_epoch']} -> {s['run_dir']}/best.pt")
        if s["val"]:
            print(_fmt(s["val"], load_manifest(cfg.cache)["target_masks"]))


if __name__ == "__main__":
    main()
