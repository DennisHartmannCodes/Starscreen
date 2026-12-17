"""Learn JWST NIRCam star/artifact masks from hand-made infill masks.

Training lives in :mod:`starscreen.train` (not re-exported, so that
``python -m starscreen.train`` is not imported twice by DataLoader workers).
"""

from .data import INPUT_CHANNELS, STATIC_MASKS, TARGET_MASKS, prepare_dataset
from .dataset import PatchDataset, TileDataset, leave_one_field_out, pos_weight
from .losses import masked_bce_dice
from .model import UNet

__all__ = [
    "INPUT_CHANNELS",
    "STATIC_MASKS",
    "TARGET_MASKS",
    "PatchDataset",
    "TileDataset",
    "UNet",
    "leave_one_field_out",
    "masked_bce_dice",
    "pos_weight",
    "prepare_dataset",
]
