# Starscreen

Learns the hand-made masks used for local pixel infilling of JWST NIRCam mosaics (PSF_MASK, OFFMASK, OUTLIER_MASK), so they can be generated automatically for new fields and the dust emission isolated.

## Approach

- **Multi-label, not one-hot.** The masks overlap (30k–130k pixels per image carry two or more), so each mask is its own sigmoid output channel.
- **CV_MASK and LOWCOV_MASK are not learned.** They are identical across all epochs of a field. LOWCOV pixels are excluded from inputs and loss.
- **Input is the raw i2d mosaic, not NO_STARS.** NO_STARS has NaNs where masks are, so it would reveal the answer to the model.
- **Time series as input.** 4 channels: per-image normalized image (robust asinh), per-field median across epochs, their difference, and a valid flag. Stars are mostly in the median, varying dust in the difference.
- **Leave-one-field-out validation.** Epochs of one field share the same sky, so validating on held-out epochs of a training field would overstate performance on new fields.

## Usage

    uv sync
    uv run python -m starscreen.prepare --masks <mask dir> --i2d <i2d dir> --out data/cache
    uv run python -m starscreen.train --all-folds        # or --test-field F, or --holdout-rows 0.2 with one field
    uv run python -m starscreen.predict runs/<run>/best.pt <i2d files or dir> --out predictions

- **prepare** pairs each mask file with its i2d mosaic by filename (`mosaic_<obs>_<filter>_<module>_pixscale<N>_...`). Both must be on the same pixel grid.
- **train** writes `best.pt`, `last.pt` and `metrics.jsonl` per run under `runs/`.
- **predict** takes every epoch of a field together, since the field median is computed from all of them. `--masks DIR` applies hand-made LOWCOV masks and scores predictions against the hand-made masks. `--tta` averages over 8 rotations/flips. `--threshold` sets the probability cut-off, for all masks or per mask.

Each `--help` lists all options.

## Prediction output

One FITS file per epoch, `<name>_predmask.fits`, on the input's pixel grid and WCS:

| Extension | Content |
|---|---|
| `PRIMARY` | Header only: input file, checkpoint, thresholds, epochs in field median, LOWCOV source |
| `PSF_MASK`, `OFFMASK`, `OUTLIER_MASK` | uint8 0/1 masks |
| `VALID` | uint8, 1 where a prediction was made |
| `PROB_*` | float32 probabilities, NaN where not valid (omit with `--no-probs`) |

## Status

- Only one of the 7 current epochs (05451005001) has a pixscale60 i2d, so the cache holds one field and one epoch so far.
- 4×50-step smoke run, scored on the full mosaic, of which 80% was used for training, so optimistic: PSF F1 0.78, OUTLIER 0.43, OFFMASK 0.25.
- Known weakness: OFFMASK and the PSF probability map fire on extended dust emission.
- LOWCOV cannot be derived from a single i2d, so on new fields predictions cover all finite pixels.
- Next: rebuild the cache once pixscale60 i2d mosaics exist for all epochs and fields, then run `--all-folds`.

## Tests

    uv run pytest

15 tests on synthetic two-field data. Covers grid checks, field medians, fold separation, row-band holdout, loss masking, the training loop, and seam-free tiled prediction with and without TTA.

`initialexploration.ipynb` is an earlier exploration of PSF centroiding with a soft-argmax network.
