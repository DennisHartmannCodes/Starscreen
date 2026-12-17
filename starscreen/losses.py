"""Multi-label segmentation loss restricted to valid pixels."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_bce_dice(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
    dice_weight: float = 1.0,
    smooth: float = 1.0,
) -> torch.Tensor:
    """BCE plus soft Dice, one independent sigmoid per channel.

    ``logits``/``target``: (B, C, H, W); ``valid``: (B, 1, H, W), 1 where the
    loss counts. BCE keeps per-pixel calibration; Dice keeps the rare channels
    (OUTLIER_MASK) from being drowned out by the background.
    """
    pw = None if pos_weight is None else pos_weight.to(logits).view(1, -1, 1, 1)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none", pos_weight=pw)
    n = (valid.sum() * logits.shape[1]).clamp_min(1.0)
    bce = (bce * valid).sum() / n

    prob = torch.sigmoid(logits) * valid
    tgt = target * valid
    dims = (0, 2, 3)
    inter = (prob * tgt).sum(dims)
    dice = 1 - (2 * inter + smooth) / (prob.sum(dims) + tgt.sum(dims) + smooth)
    return bce + dice_weight * dice.mean()
