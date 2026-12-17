"""U-Net for multi-label mask segmentation."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin: int, cout: int, groups: int) -> nn.Sequential:
    """Two 3x3 conv -> GroupNorm -> SiLU. GroupNorm, because batches of large patches are small."""
    g = math.gcd(groups, cout)
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.GroupNorm(g, cout),
        nn.SiLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.GroupNorm(g, cout),
        nn.SiLU(inplace=True),
    )


class UNet(nn.Module):
    """Classic U-Net: ``depth`` downsamplings, channels doubling from ``base``.

    Outputs one logit per target mask (apply a sigmoid per channel; the masks
    overlap, so there is no softmax). Inputs of any size are padded internally
    to a multiple of ``2**depth`` and the output is cropped back.
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        base: int = 32,
        depth: int = 4,
        groups: int = 8,
        prior: float = 0.01,
    ):
        super().__init__()
        self.depth = depth
        widths = [base * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList([_block(in_channels, widths[0], groups)])
        self.down.extend(_block(widths[i], widths[i + 1], groups) for i in range(depth))
        self.upconv = nn.ModuleList(nn.ConvTranspose2d(widths[i + 1], widths[i], 2, stride=2) for i in reversed(range(depth)))
        self.up = nn.ModuleList(_block(2 * widths[i], widths[i], groups) for i in reversed(range(depth)))
        self.head = nn.Conv2d(widths[0], out_channels, 1)
        # Start predicting "rare" everywhere instead of 50/50, so early training
        # is not dominated by the huge number of easy background pixels.
        nn.init.constant_(self.head.bias, math.log(prior / (1 - prior)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        m = 2**self.depth
        ph, pw = (-h) % m, (-w) % m
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph))  # padded pixels are zero, like invalid pixels

        skips = []
        for i, block in enumerate(self.down):
            x = block(x if i == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for upconv, block in zip(self.upconv, self.up):
            x = block(torch.cat([upconv(x), skips.pop()], dim=1))
        return self.head(x)[..., :h, :w]
