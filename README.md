# Starscreen

Learns the hand-made masks used for local pixel infilling of JWST NIRCam mosaics (PSF_MASK, OFFMASK, OUTLIER_MASK, and CV_MASK for galaxies), so they can be generated automatically for new fields and the dust emission isolated.

## Approach

- **Multi-label, not one-hot.** The masks overlap (30k–130k pixels per image carry two or more), so each mask is its own sigmoid output channel.
- **CV_MASK is learned; LOWCOV_MASK is not.** Both are identical across all epochs of a field, but for different reasons. CV_MASK marks galaxies, which do not move. LOWCOV comes from the coverage of the whole time series; its pixels are excluded from inputs and loss.
- **Input is the raw i2d mosaic, not NO_STARS.** NO_STARS has NaNs where masks are, so it would reveal the answer to the model.
- **Time series as input.** 4 channels: per-image normalized image (robust asinh), per-field median across epochs, their difference, and a valid flag. Stars are mostly in the median, varying dust in the difference.
- **Patch sampling steered at hard cases.** 384 px patches; 40% centred on a masked pixel (mask chosen uniformly, so rare masks are seen often), 15% on bright-star regions (connected PSF/OFFMASK areas of at least 2000 px) so long spikes are learned, 15% on hard negatives (bright smooth emission at least 8 px from any mask, mostly dust), the rest anywhere.
- **Variability filter for galaxies.** At prediction, with at least 5 epochs of a field, a predicted CV_MASK region is removed unless at least a quarter of it is as stable across epochs as empty sky (changes beyond noise plus 5% of the brightness count as variable). Galaxies do not change; dust does. Not applied to PSF_MASK or OFFMASK, because spikes rotate between epochs as the position angle changes.
- **Optional short-wavelength channels.** F200W can be added as 4 more input channels (image, field median, difference, valid). NIRCam takes both filters at once, so the same stars are in both, but the F200W mosaic's WCS can be hundreds of mas off the F444W grid the masks are drawn on. `starscreen.register` matches stars between the two filters, fits an affine map (about 2–3 mas residual) and resamples F200W onto the F444W grid. In training, 30% of patches lose all F200W channels and 30% of the rest lose a strip 16–96 px wide (`--sw-dropout`, `--sw-gap`), so the model falls back on F444W where F200W is missing, as in detector gaps.
- **Leave-one-field-out validation.** Epochs of one field share the same sky, so validating on held-out epochs of a training field would overstate performance on new fields.

## Usage

    uv sync
    uv run python -m starscreen.prepare --masks <mask dir> --i2d <i2d dir> --out data/cache
    uv run python -m starscreen.train --all-folds        # or --test-field F, or --holdout-rows 0.2 with one field
    uv run python -m starscreen.predict runs/<run>/best.pt <i2d files or dir> --out predictions

With F200W:

    uv run python -m starscreen.register --lw <F444W i2d dir> --sw <F200W i2d dir> --out data/sw
    uv run python -m starscreen.prepare --masks <mask dir> --i2d <i2d dir> --sw data/sw --out data/cache_sw
    uv run python -m starscreen.predict runs/<run>/best.pt <F444W i2d dir> --sw <registered F200W dir> --out predictions

- **register** pairs mosaics by visit and module, and refuses a fit with residuals above 10 mas. Its output is named like the F444W mosaic with the filter replaced, e.g. `mosaic_<obs>_F200W_modB_pixscale60_i2d.fits`.
- **prepare** pairs each mask file with its i2d mosaic by filename (`mosaic_<obs>_<filter>_<module>_pixscale<N>_...`). Both must be on the same pixel grid.
- **train** writes `best.pt`, `last.pt` and `metrics.jsonl` per run under `runs/`.
- **predict** needs `--sw` for models trained with F200W and refuses to run without it.
- **predict** takes every epoch of a field together, since the field median is computed from all of them. `--masks DIR` applies hand-made LOWCOV masks and scores predictions against the hand-made masks. `--tta` averages over 8 rotations/flips. `--threshold` sets the probability cut-off, for all masks or per mask. `--per-epoch` treats each epoch as its own field (median equals the image, difference channel zero). Use it with models trained on single-epoch fields, which never saw a real difference channel. `--variability-cut` sets the variability filter's cut-off (default 2.0, `0` turns it off) and `--variability-mask` the masks it applies to (default CV_MASK).

Each `--help` lists all options.

## Prediction output

One FITS file per epoch, `<name>_predmask.fits`, on the input's pixel grid and WCS:

| Extension | Content |
|---|---|
| `PRIMARY` | Header only: input file, F200W file (`SWSRC`), checkpoint, thresholds, epochs in field median, LOWCOV source, variability filter |
| `PSF_MASK`, `OFFMASK`, `OUTLIER_MASK`, `CV_MASK` | uint8 0/1 masks |
| `VALID` | uint8, 1 where a prediction was made |
| `PROB_*` | float32 probabilities, NaN where not valid (omit with `--no-probs`) |

## Status

**Training data.** Only one of the 7 epochs with hand-made masks (05451005001) has a matching pixscale60 i2d, so the cache holds one field and one epoch.

**Mosaics.** `scripts/make_i2d_mosaics.py` rebuilds pixscale60 i2d mosaics on the mask grid with the original settings (jwst 1.17.1, CRDS `jwst_1322.pmap`, in its own isolated environment). The original mosaics were built from JHAT-realigned, likely 1/f-corrected exposures, which are not available here. Built from the plain tweakreg exposures, the output is offset 25–78 mas (0.4–1.3 px) from the originals, so it does not line up with the hand-made masks. 08527029001 has no exposures locally at all.

**Current model.** 15 epochs × 200 steps with 384 px patches, validated on the bottom 20% of rows of the same image (optimistic): PSF F1 0.77, OUTLIER F1 0.88, CV F1 0.70 at the best epoch. OFFMASK is unscored because the held-out rows contain none. Training loss falls well below validation loss, so the model is starting to memorise its single training image.

**Trial on Maki.** Predicted 15 F444W epochs each of module A and module B with the time-series median. There are no hand-made masks, so this was judged by eye:
- Stars and bright-star spikes are found, large dust filaments are mostly left unmasked, and streaks from stars outside the field are partly marked OFFMASK.
- Masks are ragged, spikes are labelled PSF in some places and OFFMASK in others, dust next to stars is sometimes masked, and fragments appear along footprint edges.
- Module A, never seen in training, varies more between epochs (OFFMASK 0.3–1.8% of valid pixels, against 0.5–0.9% for module B).
- These module A and module B notes are from the model before CV_MASK was learned. With the current model and the variability filter, module B has 58–62 of 66 galaxy candidates more than half masked (previously 10–13), and spike masks follow the spikes more closely.
- Dust is still falsely masked. On bright smooth emission away from detected sources, PSF_MASK marks about 5% and CV_MASK 1.5–1.7% (3.4–4.1% without the filter). Multi-epoch training data should help most, since the model has never seen a non-zero difference channel.

**F200W trial.** Same training run with F200W channels added, first without channel dropout (`runs/v3sw`), then with it (`runs/v4swdrop`):
- Held-out rows: validation loss 0.69 against 0.61 without F200W, PSF F1 0.75 vs 0.77, CV F1 0.69 vs 0.70. With one training image, the extra channels mostly help the model memorise it faster.
- Maki module B: bright stars are masked as one solid region with spikes, where the F444W-only model was patchy and labelled some spikes OFFMASK. Galaxies are found about as often (57–59 of 66), but with less of each marked CV_MASK. Fewer off-field streaks are marked.
- Dust: the earlier "about 5% PSF_MASK on dust" figure was mostly bright-star halos. On red dust away from bright stars, both models mask under 0.5%. False positives remain on dust filaments next to stars.
- Without dropout the model depends entirely on F200W: blanking it drops validation F1 to 0.12 for every mask. With dropout it holds up (PSF 0.75, OUTLIER 0.77, CV 0.68 with F200W blanked). Its training loss tracks the F444W-only model's instead of falling faster.
- With dropout on Maki module B: galaxies are back to the F444W-only level (57–61 of 66). Bright stars keep the solid cores without stray OFFMASK patches. Off-field streaks are marked again, and fewer dust filaments next to stars are masked.
- On held-out rows of the one training image, F200W does not yet improve the scores. Kept as an option; the F444W-only model stays current until there is multi-epoch training data to compare on.

**Limits.** LOWCOV cannot be derived from a single i2d, so on new fields predictions cover all finite pixels.

**Next.**
- Get original-alignment pixscale60 mosaics (or the JHAT-realigned exposures) for all epochs and fields, rebuild the cache and run `--all-folds`.
- Hand-mask one or two Maki epochs so predictions there can be scored.

## Tests

    uv run pytest

23 tests on synthetic data. Covers grid checks, field medians, fold separation, row-band holdout, patch sampling, loss masking, the training loop, seam-free tiled prediction with and without TTA, per-epoch prediction, the variability filter, F200W registration and F200W channels end to end.

`initialexploration.ipynb` is an earlier exploration of PSF centroiding with a soft-argmax network.
