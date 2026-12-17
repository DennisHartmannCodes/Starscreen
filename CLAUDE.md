# Starscreen: context for agents

Read this first, then `README.md` (approach, usage, current results). This file covers what the README doesn't: where the data lives, how the user likes to work, pitfalls already hit, and what to do when new data arrives.

## Goal

Learn the hand-made masks used for local pixel infilling of JWST NIRCam F444W mosaics, so the dust emission (light echoes) can be isolated automatically for new epochs and fields. The masks to learn are PSF_MASK (stars and spikes), OFFMASK (streaks and spikes from sources outside the field), OUTLIER_MASK (outlier pixels) and CV_MASK (galaxies). LOWCOV_MASK is not learned: it comes from coverage of the whole time series.

The user is an astronomer and comfortable with Python and JWST data. There are 7 masked epochs now; about 45 more are coming, covering time series of 3 highly varying fields. Only F444W gets hand masks. F200W is extra input only.

## Working with this user

- Commit and push only when asked. Report results first and let the user decide.
- There is no `gh` CLI. "Open/merge a PR" has meant merging and pushing to `main` directly. Commits go straight to `main` on `origin` (GitHub).
- Clear notebook outputs before committing a notebook. `view_maki_modB_masks.ipynb` usually has saved outputs from the user's own runs; leave it out of commits unless asked.
- Keep the README **Status** section current when results change. It is the project log.
- Compare a new model against the previous one on the same split and the same Maki checks before recommending it. Be plain about results that don't improve.
- Runs on an Apple M5 Max (64 GB RAM, `mps` device). `uv run` prints a harmless warning about `VIRTUAL_ENV` pointing at miniconda.

## Layout

| Path | What |
|---|---|
| `starscreen/data.py` | Mask/i2d pairing by filename, normalization (robust asinh), sampling coordinates, cache (`prepare_dataset`, manifest v2) |
| `starscreen/prepare.py` | CLI for building the cache |
| `starscreen/register.py` | Star-matched affine registration of F200W onto the F444W grid |
| `starscreen/dataset.py` | `make_input` (shared by training and prediction), `PatchDataset` (steered sampling, F200W dropout), `TileDataset`, folds |
| `starscreen/model.py`, `losses.py` | U-Net (GroupNorm), masked BCE + Dice |
| `starscreen/train.py` | `TrainConfig`, training loop, `load_model`. Not re-exported from `__init__` (avoids a runpy double import) |
| `starscreen/predict.py` | Tiled full-mosaic prediction, TTA, variability filter, FITS output |
| `scripts/make_i2d_mosaics.py` | Rebuild pixscale60 i2d mosaics with jwst 1.17.1 (own pinned env); see the alignment caveat below |
| `tests/test_pipeline.py` | 23 tests on synthetic FITS; `uv run pytest` (~75 s) |
| `view_maki_modB_masks.ipynb` | Inspect Maki module B predictions, galaxy cutouts |
| `initialexploration.ipynb` | The user's earlier PSF-centroiding exploration |

## Data (outside the repo; `data/` and `runs/` are git-ignored)

- **Hand masks:** `~/Downloads/iter7_infills/mosaic_<visit>_F444W_modB_pixscale60_infill_v13.fits`, 7 epochs: 05451 visits 001–005 and 012, plus 08527029001. Primary HDU is the infilled image (EXTNAME NO_STARS, NaN where masked, so never use it as input). Mask extensions are PSF_MASK, OFFMASK, OUTLIER_MASK, CV_MASK, LOWCOV_MASK. Grid: 3853×3802 at 0.06".
- **Training i2d:** only `~/Downloads/mosaic_05451005001_F444W_modB_pixscale60_i2d.fits` matches a mask file on the same grid. So the cache holds one epoch of one field.
- **Its F200W:** `~/Desktop/Mab quarantine/mosaic_05451005001_F200W_modB_pixscale30_i2d.fits` (pixscale30, its own grid, WCS 256 mas off the F444W).
- **Reference grids:** `~/casA_light_echos/ref_wcs_mod{A,B}_{30,60}.asdf`; `ref_wcs_modB_60.asdf` matches the mask grid exactly.
- **Tweakreg exposures:** `~/Desktop/anger/ECHOW1-NIRCAM` (input to the mosaic script).
- **Maki trial field (no hand masks):** `~/Maki/mos_iter1/nosub_outputs`, 15 visits (08527…), F200W pixscale30 and F444W pixscale60, modules A and B.

Local outputs:
- `data/cache` (F444W only), `data/cache_sw` (with F200W)
- `data/sw` (training F200W registered), `data/sw_maki` (30 Maki F200W registered, modules A and B)
- `data/maki_modB_lw` (symlinks to the Maki F444W module B mosaics, so predict doesn't pick up F200W)
- `data/predictions/maki_modB` (v2), `maki_modB_v3sw`, `maki_modB_v4swdrop`
- `data/predictions/maki_modA` (14 GB, from the first model before CV_MASK was learned; stale, can be deleted or rerun)

## Models (`runs/`, all trained with `--holdout-rows 0.2 --epochs 15 --steps-per-epoch 200`, about 13 min each)

| Run | Inputs | Held-out rows (best epoch) | Notes |
|---|---|---|---|
| `runs/rows-0.80` | F444W, no CV_MASK | – | First model, superseded |
| `runs/v2/rows-0.80` | F444W | PSF 0.77, OUTLIER 0.88, CV 0.70 | **Current model** |
| `runs/v3sw/rows-0.80` | F444W + F200W | PSF 0.75, OUTLIER 0.44, CV 0.69 | Fails when F200W is blanked (F1 0.12) |
| `runs/v4swdrop/rows-0.80` | F444W + F200W, channel dropout | PSF 0.72, OUTLIER 0.76, CV 0.61 | Robust without F200W; best on Maki by eye |

The held-out rows are from the one training image, so these scores are optimistic and noisy. OUTLIER has only 98 positive pixels there, and OFFMASK has none. Best epoch is chosen by mean F1.

## Pitfalls already hit

- **Alignment.** The original F444W mosaics were built from JHAT-realigned (likely 1/f-corrected) exposures that are not available here. Rebuilding with `scripts/make_i2d_mosaics.py` from plain tweakreg exposures gives a 25–78 mas offset from the hand masks, so rebuilt mosaics can't be used for training. Ask the user for original-alignment mosaics or the realigned exposures.
- **F200W WCS** can be far off the F444W grid (256 mas on the training epoch; only 3–15 mas on Maki). Always run `starscreen.register`; it refuses fits above 10 mas residual.
- **Same sky, different grid.** Prediction groups epochs by field and grid size. A folder holding both filters is handled, but the field median must only combine epochs on one grid.
- **The mosaic script's environment** needs `exclude-newer` (in the script header) because newer crds/stdatamodels break jwst 1.17.1.
- **photutils 3.x** names DAOStarFinder columns `x_centroid`/`y_centroid`. `WCS.all_world2pix` returns 0-d arrays; cast with `float()`.
- **The dust measure in the Maki checks** (bright smooth emission away from sources) is dominated by bright-star halos. Exclude bright-star zones before calling anything a dust false positive.
- **CV_MASK** was first wrongly treated as unlearnable. It is the galaxy mask, static across epochs, and is learned.

## When new masked data arrives

1. Pair each new mask file with an i2d mosaic on **exactly** the mask grid; `prepare` checks this and skips unmatched files. Check alignment against the masks if the mosaics were rebuilt.
2. For F200W, register every epoch: `uv run python -m starscreen.register --lw <F444W dir> --sw <F200W dir> --out data/sw`.
3. Rebuild the caches (`prepare`, with and without `--sw`). Once there are several fields, train with `--all-folds` (leave-one-field-out), not `--holdout-rows`.
4. Compare an F444W-only model against an F200W-with-dropout model per fold and per mask. Multi-epoch fields also give the model a real difference channel for the first time; so far it has only seen a zero difference. Watch whether dust false positives drop.
5. Re-run the Maki checks (notebook; galaxy recovery and dust away from bright stars) and update the README Status.

Other open items: hand-mask one or two Maki epochs so predictions there can be scored; rerun module A with the current model.
