import json

import numpy as np
import pytest
import torch
from astropy.io import fits

from starscreen import (
    TARGET_MASKS,
    PatchDataset,
    TileDataset,
    leave_one_field_out,
    masked_bce_dice,
    pos_weight,
    prepare_dataset,
)
from starscreen.data import epoch_key

H, W = 96, 112


def _header(ra, dec):
    h = fits.Header()
    h.update(CTYPE1="RA---TAN", CTYPE2="DEC--TAN", CRVAL1=ra, CRVAL2=dec, CRPIX1=W / 2, CRPIX2=H / 2,
             CDELT1=1.6666666666666e-05, CDELT2=1.6666666666666e-05, CUNIT1="deg", CUNIT2="deg")
    return h


def _write_epoch(mask_dir, i2d_dir, obs, ra, dec, rng, shift_grid=False):
    key = f"mosaic_{obs}_F444W_modB_pixscale60"
    hdr = _header(ra, dec)
    sci = rng.normal(0.4, 0.01, (H, W)).astype(np.float32)
    sci[:, :8] = np.nan  # off-footprint strip
    stars = np.zeros((H, W), bool)
    for y, x in rng.integers(10, [H - 10, W - 10], size=(5, 2)):
        sci[y - 2 : y + 3, x - 2 : x + 3] += 5.0
        stars[y - 3 : y + 4, x - 3 : x + 4] = True
    lowcov = np.zeros((H, W), bool)
    lowcov[-6:] = True
    masks = {
        "CV_MASK": np.zeros((H, W), bool),
        "PSF_MASK": stars,
        "OFFMASK": np.roll(stars, 2, axis=1),  # overlaps PSF_MASK, as in the real data
        "OUTLIER_MASK": np.zeros((H, W), bool),
        "LOWCOV_MASK": lowcov,
    }
    masks["OUTLIER_MASK"][40, 50] = True
    masks["CV_MASK"][60:66, 20:28] = True  # a "galaxy"
    hdus = [fits.PrimaryHDU(np.nan_to_num(sci).astype(np.float64), header=hdr)]
    hdus[0].header["EXTNAME"] = "NO_STARS"
    hdus += [fits.ImageHDU(m.astype(np.uint8), header=hdr, name=n) for n, m in masks.items()]
    fits.HDUList(hdus).writeto(mask_dir / f"{key}_infill_v13.fits")

    sci_hdr = _header(ra, dec)
    if shift_grid:
        sci_hdr["CRPIX1"] += 3
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(sci, header=sci_hdr, name="SCI")]).writeto(i2d_dir / f"{key}_i2d.fits")
    return key


@pytest.fixture
def cache(tmp_path):
    rng = np.random.default_rng(0)
    mask_dir, i2d_dir = tmp_path / "masks", tmp_path / "i2d" / "nested"
    mask_dir.mkdir()
    i2d_dir.mkdir(parents=True)
    for obs, (ra, dec) in zip(["01000001001", "01000002001", "02000001001", "02000002001"],
                              [(10.0, 20.0), (10.0, 20.0), (150.0, -30.0), (150.0, -30.0)]):
        _write_epoch(mask_dir, i2d_dir, obs, ra, dec, rng)
    # a mask file with no i2d is reported, not fatal
    fits.HDUList([fits.PrimaryHDU(np.zeros((2, 2)), header=_header(0, 0))]).writeto(
        mask_dir / "mosaic_09000001001_F444W_modB_pixscale60_infill_v13.fits")
    out = tmp_path / "cache"
    manifest = prepare_dataset(mask_dir, [tmp_path / "i2d"], out)
    return out, manifest


def test_epoch_key():
    assert epoch_key("mosaic_05451005001_F444W_modB_pixscale60_infill_v13.fits") == "mosaic_05451005001_F444W_modB_pixscale60"
    assert epoch_key("/x/mosaic_05451005001_F444W_modB_pixscale60_i2d.fits") == "mosaic_05451005001_F444W_modB_pixscale60"
    assert epoch_key("infill_1.fits") is None


def test_manifest_groups_fields(cache):
    out, m = cache
    assert len(m["epochs"]) == 4
    assert sorted(len(v) for v in m["fields"].values()) == [2, 2]
    assert m["missing_i2d"] == ["mosaic_09000001001_F444W_modB_pixscale60"]
    for e in m["epochs"]:
        assert e["positives"]["PSF_MASK"] > 0
        assert e["n_valid"] < H * W  # NaN strip and LOWCOV rows excluded
    json.loads((out / "manifest.json").read_text())


def test_field_median_is_nanmedian_of_epochs(cache):
    out, m = cache
    field, keys = next(iter(m["fields"].items()))
    imgs = np.stack([np.load(out / "epochs" / f"{k}.image.npy").astype(np.float32) for k in keys])
    med = np.load(out / "fields" / f"{field}.median.npy").astype(np.float32)
    with pytest.warns(RuntimeWarning, match="All-NaN"):
        expected = np.nanmedian(imgs, 0)
    np.testing.assert_allclose(med, expected, atol=1e-2, equal_nan=True)


def test_folds_hold_out_whole_fields(cache):
    out, m = cache
    folds = leave_one_field_out(out)
    assert len(folds) == 2
    for f in folds:
        assert set(f.test_keys) == set(m["fields"][f.test_field])
        assert not set(f.train_keys) & set(f.test_keys)


def test_patch_dataset_shapes_and_determinism(cache):
    out, m = cache
    keys = [e["key"] for e in m["epochs"]]
    ds = PatchDataset(out, keys, patch_size=32, length=20, pos_fraction=1.0, bright_fraction=0, dust_fraction=0,
                      min_valid=0.5)
    x, y, v = ds[0]
    assert x.shape == (4, 32, 32) and y.shape == (len(TARGET_MASKS), 32, 32) and v.shape == (1, 32, 32)
    assert torch.isfinite(x).all()
    assert (x[:3][v.expand(3, -1, -1) == 0] == 0).all()
    assert all(torch.equal(a, b) for a, b in zip(ds[3], ds[3]))
    ds.set_epoch(1)
    assert not torch.equal(ds[3][0], PatchDataset(out, keys, patch_size=32, length=20, pos_fraction=1.0,
                                                  bright_fraction=0, dust_fraction=0)[3][0])
    # positive oversampling actually finds masks
    assert sum(ds[i][1].sum() > 0 for i in range(20)) >= 15


def test_tile_dataset_covers_valid_region(cache):
    out, m = cache
    key = m["epochs"][0]["key"]
    ds = TileDataset(out, [key], patch_size=32)
    covered = np.zeros((H, W), bool)
    for k, y0, x0 in ds.tiles:
        covered[y0 : y0 + 32, x0 : x0 + 32] = True
    valid = np.load(out / "epochs" / f"{key}.valid.npy")
    assert covered[valid].all()
    x, y, v = ds[0]
    assert x.shape == (4, 32, 32)


def test_loss_and_dataloader(cache):
    out, m = cache
    keys = [e["key"] for e in m["epochs"]]
    ds = PatchDataset(out, keys, patch_size=32, length=8)
    x, y, v = next(iter(torch.utils.data.DataLoader(ds, batch_size=4, num_workers=2)))
    logits = torch.zeros_like(y, requires_grad=True)
    loss = masked_bce_dice(logits, y, v, pos_weight=pos_weight(out, keys))
    loss.backward()
    assert torch.isfinite(loss) and logits.grad is not None
    # pixels outside `valid` do not affect the loss
    y2 = y.clone()
    y2[v.expand_as(y) == 0] = 1 - y2[v.expand_as(y) == 0]
    assert torch.allclose(loss, masked_bce_dice(logits, y2, v, pos_weight=pos_weight(out, keys)))


def test_grid_mismatch_is_rejected(tmp_path):
    mask_dir, i2d_dir = tmp_path / "m", tmp_path / "i"
    mask_dir.mkdir()
    i2d_dir.mkdir()
    _write_epoch(mask_dir, i2d_dir, "03000001001", 1.0, 2.0, np.random.default_rng(1), shift_grid=True)
    with pytest.raises(ValueError, match="different pixel grids"):
        prepare_dataset(mask_dir, [i2d_dir], tmp_path / "c")


def test_unet_handles_any_input_size():
    from starscreen import UNet

    model = UNet(in_channels=4, out_channels=3, base=8, depth=3)
    for h, w in [(32, 32), (37, 50)]:
        out = model(torch.zeros(2, 4, h, w))
        assert out.shape == (2, 3, h, w)
    # head bias starts at the rare-class prior
    assert torch.sigmoid(model(torch.zeros(1, 4, 16, 16))).mean() < 0.1


def test_row_range_keeps_train_and_val_apart(cache):
    out, m = cache
    keys = [e["key"] for e in m["epochs"]]
    cut = round(0.6 * H)
    train_ds = PatchDataset(out, keys, patch_size=32, length=200, row_range=(0, 0.6))
    rows = []
    orig = train_ds.reader.sample
    train_ds.reader.sample = lambda i, y0, x0, s: rows.append(y0) or orig(i, y0, x0, s)
    for i in range(200):
        train_ds[i]
    assert max(rows) + 32 <= cut
    val_ds = TileDataset(out, keys, patch_size=32, row_range=(0.6, 1.0))
    assert len(val_ds) > 0 and min(y for _, y, _ in val_ds.tiles) >= cut
    with pytest.raises(ValueError, match="narrower"):
        PatchDataset(out, keys, patch_size=64, row_range=(0.6, 1.0))


def test_training_runs_all_folds_and_reloads(cache, tmp_path):
    from starscreen.train import TrainConfig, load_model, train, train_all_folds

    out, m = cache
    cfg = TrainConfig(cache=str(out), out=str(tmp_path / "runs"), epochs=2, steps_per_epoch=3, batch_size=2,
                      patch_size=32, base=8, depth=2, workers=0, device="cpu")
    s = train_all_folds(cfg)
    assert len(s["folds"]) == 2
    for fold in s["folds"]:
        assert (tmp_path / "runs" / fold["run"] / "best.pt").exists()
        lines = (tmp_path / "runs" / fold["run"] / "metrics.jsonl").read_text().splitlines()
        assert len(lines) == 2
    assert (tmp_path / "runs" / "cv_summary.json").exists()

    s = train(TrainConfig(**{**cfg.__dict__, "holdout_rows": 0.4}))
    model, ckpt = load_model(s["run_dir"] + "/best.pt")
    assert ckpt["split"]["val_rows"] == [0.6, 1.0] or ckpt["split"]["val_rows"] == (0.6, 1.0)
    assert model(torch.zeros(1, 4, 32, 32)).shape == (1, len(TARGET_MASKS), 32, 32)

    with pytest.raises(ValueError, match="Unknown field"):
        train(TrainConfig(**{**cfg.__dict__, "test_field": "nope"}))


class _Pointwise(torch.nn.Module):
    """1x1 conv: output at a pixel depends only on that pixel, so tiling must be exact."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.head = torch.nn.Conv2d(4, 3, 1)

    def forward(self, x):
        return self.head(x)


@pytest.mark.parametrize("tta", [False, True])
def test_tiled_prediction_has_no_seams(tta):
    from starscreen.dataset import make_input
    from starscreen.predict import predict_probs

    rng = np.random.default_rng(0)
    image = rng.normal(size=(70, 90)).astype(np.float32)
    median = rng.normal(size=(70, 90)).astype(np.float32)
    valid = np.ones((70, 90), bool)
    valid[:, :5] = False
    model = _Pointwise()
    tiled = predict_probs(model, image, median, valid, patch_size=32, overlap=8, batch_size=3, tta=tta)
    x, v = make_input(image, median, valid)
    whole = torch.sigmoid(model(torch.from_numpy(x)[None]))[0].detach().numpy()
    whole[:, ~v] = 0
    np.testing.assert_allclose(tiled, whole, atol=1e-5)


def test_parse_thresholds():
    from starscreen.predict import parse_thresholds

    names = list(TARGET_MASKS)
    assert parse_thresholds(None, names, 0.5) == dict.fromkeys(names, 0.5)
    t = parse_thresholds(["0.4", "PSF_MASK=0.3"], names, 0.5)
    assert t["PSF_MASK"] == 0.3 and t["OFFMASK"] == 0.4
    with pytest.raises(ValueError):
        parse_thresholds(["NOPE=0.1"], names, 0.5)
    with pytest.raises(ValueError):
        parse_thresholds(["1.5"], names, 0.5)


def test_predict_writes_fits_on_input_grid(cache, tmp_path):
    from pathlib import Path

    from starscreen.predict import main as predict_main
    from starscreen.train import TrainConfig, train

    out, m = cache
    s = train(TrainConfig(cache=str(out), out=str(tmp_path / "runs"), holdout_rows=0.4, epochs=1, steps_per_epoch=2,
                          batch_size=2, patch_size=32, base=8, depth=2, workers=0, device="cpu"))
    i2d_dir = Path(m["epochs"][0]["i2d_path"]).parent
    mask_dir = Path(m["epochs"][0]["mask_path"]).parent
    pred_dir = tmp_path / "pred"
    predict_main([s["run_dir"] + "/best.pt", str(i2d_dir), "--out", str(pred_dir), "--masks", str(mask_dir),
                  "--device", "cpu", "--tta", "--threshold", "PSF_MASK=0.3"])

    outputs = sorted(pred_dir.glob("*_predmask.fits"))
    assert len(outputs) == 4
    e = m["epochs"][0]
    with fits.open(pred_dir / f"{e['key']}_predmask.fits") as h, fits.open(e["i2d_path"]) as src:
        assert [x.name for x in h] == ["PRIMARY", *TARGET_MASKS, "VALID", *(f"PROB_{n}" for n in TARGET_MASKS)]
        assert h["PSF_MASK"].data.shape == src["SCI"].data.shape
        assert set(np.unique(h["PSF_MASK"].data)) <= {0, 1}
        assert h["PSF_MASK"].header["CRVAL1"] == pytest.approx(src["SCI"].header["CRVAL1"])
        assert h[0].header["NFLDEPO"] == 2 and h[0].header["THRESH1"] == 0.3
        valid = h["VALID"].data.astype(bool)
        assert np.isnan(h["PROB_PSF_MASK"].data[~valid]).all()
        assert np.isfinite(h["PROB_PSF_MASK"].data[valid]).all()
        assert (h["PSF_MASK"].data[~valid] == 0).all()
        # LOWCOV from the hand-made mask file was applied
        with fits.open(e["mask_path"]) as mf:
            assert not (valid & mf["LOWCOV_MASK"].data.astype(bool)).any()

    with pytest.raises(FileExistsError):
        predict_main([s["run_dir"] + "/best.pt", str(i2d_dir), "--out", str(pred_dir), "--device", "cpu"])


def test_predict_per_epoch_ignores_other_epochs(cache, tmp_path):
    from pathlib import Path

    from starscreen.predict import predict
    from starscreen.train import TrainConfig, train

    out, m = cache
    s = train(TrainConfig(cache=str(out), out=str(tmp_path / "runs"), holdout_rows=0.4, epochs=1, steps_per_epoch=1,
                          batch_size=2, patch_size=32, base=8, depth=2, workers=0, device="cpu"))
    i2d_dir = Path(m["epochs"][0]["i2d_path"]).parent
    res = predict(s["run_dir"] + "/best.pt", [i2d_dir], tmp_path / "pe", device="cpu", per_epoch=True)
    assert len(res) == 4 and len({r["field"] for r in res}) == 4
    with fits.open(res[0]["output"]) as h:
        assert h[0].header["NFLDEPO"] == 1


def test_bright_star_and_dust_sampling(tmp_path, monkeypatch):
    import starscreen.data as data

    rng = np.random.default_rng(3)
    mask_dir, i2d_dir = tmp_path / "m", tmp_path / "i"
    mask_dir.mkdir()
    i2d_dir.mkdir()
    for obs in ["04000001001", "04000002001"]:
        _write_epoch(mask_dir, i2d_dir, obs, 5.0, 6.0, rng)
    monkeypatch.setattr(data, "BRIGHT_MIN_AREA", 50)  # synthetic stars are small
    out = tmp_path / "c"
    m = prepare_dataset(mask_dir, [i2d_dir], out)
    e = m["epochs"][0]
    assert e["sampling_pixels"]["_BRIGHT"] > 0 and e["sampling_pixels"]["_DUST"] > 0

    pos = np.load(out / "epochs" / f"{e['key']}.pos.npz")
    target = np.load(out / "epochs" / f"{e['key']}.target.npy")
    from scipy import ndimage

    dist = ndimage.distance_transform_edt(~target.any(0))
    assert (dist[tuple(pos["_DUST"].T)] > data.DUST_CLEARANCE - 1).all()  # hard negatives stay clear of masks

    keys = [r["key"] for r in m["epochs"]]
    for kind, coords in (("bright", pos["_BRIGHT"]), ("dust", pos["_DUST"])):
        fr = dict(pos_fraction=0.0, bright_fraction=1.0 if kind == "bright" else 0.0,
                  dust_fraction=1.0 if kind == "dust" else 0.0)
        ds = PatchDataset(out, [e["key"]], patch_size=32, length=30, min_valid=0.0, augment=False, **fr)
        seen = []
        orig = ds.reader.sample
        ds.reader.sample = lambda i, y0, x0, size: seen.append((y0, x0)) or orig(i, y0, x0, size)
        for i in range(30):
            ds[i]
        hits = [((coords[:, 0] >= y0) & (coords[:, 0] < y0 + 32) & (coords[:, 1] >= x0) & (coords[:, 1] < x0 + 32)).any()
                for y0, x0 in seen]
        assert all(hits), kind

    with pytest.raises(ValueError, match="fractions"):
        PatchDataset(out, keys, patch_size=32, pos_fraction=0.8, bright_fraction=0.3)


def test_old_cache_version_is_rejected(cache):
    from starscreen.data import load_manifest

    out, _ = cache
    m = json.loads((out / "manifest.json").read_text())
    m["version"] = 1
    (out / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ValueError, match="rerun"):
        load_manifest(out)


def test_group_fields_separates_grids_at_same_position():
    from pathlib import Path

    from starscreen.predict import Epoch, group_fields

    def ep(name, nx):
        h = _header(10.0, 20.0)
        h["NAXIS1"], h["NAXIS2"] = nx, nx
        return Epoch(name, Path(f"{name}_i2d.fits"), h, np.zeros((nx, nx), np.float32), np.ones((nx, nx), bool))

    groups = group_fields([ep("a", 64), ep("b", 64), ep("c", 128)])
    assert sorted(len(g) for g in groups.values()) == [1, 2]


def test_temporal_scatter_flags_varying_not_bright_static():
    from starscreen.predict import drop_variable_regions, noise_scaled, temporal_scatter

    rng = np.random.default_rng(5)
    n, H, W = 8, 80, 80
    zs = []
    for t in range(n):
        img = rng.normal(0, 1.0, (H, W)).astype(np.float32)
        img[10:20, 10:20] += 500 * (1 + 0.02 * rng.normal())  # bright static "galaxy", ~2% calibration jitter
        img[50:60, 50:60] += 30 * (t % 2)  # "dust" switching on and off
        zs.append(noise_scaled(img))
    sc = temporal_scatter(zs)
    assert np.median(sc[30:45, 30:45]) == pytest.approx(1.0, abs=0.3)  # empty sky ~1
    assert np.median(sc[10:20, 10:20]) < 2.0  # bright but static: not variable
    assert np.median(sc[50:60, 50:60]) > 5.0  # varying

    mask = np.zeros((H, W), bool)
    mask[10:20, 10:20] = True
    mask[50:60, 50:60] = True
    kept, dropped = drop_variable_regions(mask, sc, 2.0)
    assert dropped == 1 and kept[15, 15] and not kept[55, 55]
    # a static galaxy with a generous outline over varying surroundings is kept
    halo = np.zeros((H, W), bool)
    halo[8:22, 8:22] = True  # 196 px, of which the static 100 px core is about half
    halo[50:60, 50:60] = False
    assert drop_variable_regions(halo, sc, 2.0)[1] == 0
    assert drop_variable_regions(np.zeros((H, W), bool), sc, 2.0)[1] == 0


def test_variability_filter_skipped_with_few_epochs(cache, tmp_path):
    from pathlib import Path

    from starscreen.predict import predict
    from starscreen.train import TrainConfig, train

    out, m = cache
    s = train(TrainConfig(cache=str(out), out=str(tmp_path / "runs"), holdout_rows=0.4, epochs=1, steps_per_epoch=1,
                          batch_size=2, patch_size=32, base=8, depth=2, workers=0, device="cpu"))
    i2d_dir = Path(m["epochs"][0]["i2d_path"]).parent
    res = predict(s["run_dir"] + "/best.pt", [i2d_dir], tmp_path / "p", device="cpu")  # 2 epochs per field < 5
    assert all(r["variable_regions_removed"] == {} for r in res)
    with fits.open(res[0]["output"]) as h:
        assert h[0].header["VARCUT"] == 0.0
    res = predict(s["run_dir"] + "/best.pt", [i2d_dir], tmp_path / "p2", device="cpu", min_var_epochs=2)
    with fits.open(res[0]["output"]) as h:
        assert h[0].header["VARCUT"] == 2.0 and "VARDRP4" in h[0].header  # CV_MASK is the 4th mask
    with pytest.raises(ValueError, match="not outputs"):
        predict(s["run_dir"] + "/best.pt", [i2d_dir], tmp_path / "p3", device="cpu", variability_masks=("NOPE",))


def _star_field(shape, stars, sigma, rng, noise=0.01):
    """Gaussian stars at (x, y) positions on a noisy background."""
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    img = rng.normal(0.1, noise, shape)
    for (x, y), f in stars:
        img += f * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
    return img.astype(np.float32)


def test_register_recovers_known_offset():
    from starscreen.register import register, resample

    rng = np.random.default_rng(1)
    Hl, Wl = 240, 260
    lw_stars = [((x, y), f) for x, y, f in zip(rng.uniform(15, Wl - 15, 120), rng.uniform(15, Hl - 15, 120),
                                               rng.uniform(5, 40, 120))]
    # SW pixels are half the size and offset by (1.3, -2.2) SW pixels; the SW WCS ignores the offset.
    true = np.array([[2.0, 0.0], [0.0, 2.0], [0.5 + 1.3, 0.5 - 2.2]])
    sw_stars = [((np.array([x, y, 1.0]) @ true), f) for (x, y), f in lw_stars]
    lw = _star_field((Hl, Wl), lw_stars, 1.2, rng)
    sw = _star_field((2 * Hl, 2 * Wl), [((p[0], p[1]), f) for p, f in sw_stars], 1.4, rng)
    hl = _header(10.0, 20.0)
    hl.update(CRPIX1=Wl / 2, CRPIX2=Hl / 2)
    hs = _header(10.0, 20.0)
    hs.update(CDELT1=hl["CDELT1"] / 2, CDELT2=hl["CDELT2"] / 2, CRPIX1=Wl + 0.5, CRPIX2=Hl + 0.5)

    reg = register(lw, hl, sw, hs, snr=10, search_arcsec=0.4)
    assert reg.n_used >= 50
    np.testing.assert_allclose(reg.coef, true, atol=0.05)
    assert reg.rms_mas < 3 and reg.wcs_rms_mas > 60

    out = resample(sw, reg.coef, lw.shape)
    assert out.shape == lw.shape
    # Stars land where the LW stars are: brightest LW star is a peak in the resampled SW too.
    (x, y), _ = max(lw_stars, key=lambda s: s[1])
    yi, xi = int(round(y)), int(round(x))
    win = out[yi - 2 : yi + 3, xi - 2 : xi + 3]
    assert np.unravel_index(np.nanargmax(win), win.shape) == (2, 2)


def test_sw_channels_train_and_predict(tmp_path):
    from starscreen.data import sw_key
    from starscreen.predict import predict
    from starscreen.train import TrainConfig, load_model, train

    rng = np.random.default_rng(0)
    mask_dir, i2d_dir, sw_dir = tmp_path / "masks", tmp_path / "i2d", tmp_path / "sw"
    for d in (mask_dir, i2d_dir, sw_dir):
        d.mkdir()
    keys = [_write_epoch(mask_dir, i2d_dir, obs, 10.0, 20.0, rng) for obs in ["01000001001", "01000002001"]]
    for k in keys:  # "registered" SW on the LW grid, with a detector gap
        with fits.open(i2d_dir / f"{k}_i2d.fits") as h:
            sci, hdr = h["SCI"].data.copy(), h["SCI"].header
        sci[:, 50:54] = np.nan
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(sci * 2, header=hdr, name="SCI")]).writeto(
            sw_dir / f"{sw_key(k, 'F200W')}_i2d.fits")
    assert sw_key(keys[0], "F200W") == "mosaic_01000001001_F200W_modB_pixscale60"

    out = tmp_path / "cache"
    m = prepare_dataset(mask_dir, [i2d_dir], out, sw_dirs=[sw_dir])
    assert m["input_channels"][4:] == ["sw_image", "sw_field_median", "sw_difference", "sw_valid"]
    assert m["sw_filter"] == "F200W" and m["missing_sw"] == []
    ds = PatchDataset(out, keys, patch_size=32, length=4, pos_fraction=1.0, bright_fraction=0, dust_fraction=0)
    x, _, v = ds[0]
    assert x.shape == (8, 32, 32)
    assert (x[7] <= x[3]).all()  # SW valid only where LW valid

    def sw_kinds(**kw):
        d = PatchDataset(out, keys, patch_size=32, length=200, pos_fraction=1.0, bright_fraction=0, dust_fraction=0,
                         augment=False, **kw)
        kinds = []
        for i in range(len(d)):
            xs, _, _ = d[i]
            cols = (xs[7] > 0).any(0)
            had = (xs[3] > 0).any(0)
            kinds.append("none" if not (xs[7] > 0).any() else "strip" if (had & ~cols).any() else "full")
            assert (xs[4:7][:, xs[7] == 0] == 0).all()  # dropped pixels look like missing SW
        return kinds

    k = sw_kinds(sw_dropout=0.5, sw_gap=0.0)
    assert 60 < k.count("none") < 140
    k = sw_kinds(sw_dropout=0.0, sw_gap=1.0)
    assert k.count("none") == 0 and k.count("strip") > 150
    k = sw_kinds()
    assert k.count("none") == 0  # off by default in the dataset

    s = train(TrainConfig(cache=str(out), out=str(tmp_path / "runs"), holdout_rows=0.4, epochs=1, steps_per_epoch=2,
                          batch_size=2, patch_size=32, base=8, depth=2, workers=0, device="cpu"))
    ckpt_path = s["run_dir"] + "/best.pt"
    model, ckpt = load_model(ckpt_path)
    assert ckpt["model_kwargs"]["in_channels"] == 8 and ckpt["sw_filter"] == "F200W"

    with pytest.raises(ValueError, match="--sw"):
        predict(ckpt_path, [i2d_dir], tmp_path / "p0", device="cpu")
    res = predict(ckpt_path, [i2d_dir], tmp_path / "pred", device="cpu", sw_inputs=[sw_dir])
    assert len(res) == 2
    with fits.open(res[0]["output"]) as h:
        assert h[0].header["SWSRC"].endswith("_i2d.fits")

    # Without the SW partner an epoch is skipped at prepare time.
    (sw_dir / f"{sw_key(keys[1], 'F200W')}_i2d.fits").unlink()
    m = prepare_dataset(mask_dir, [i2d_dir], tmp_path / "cache2", sw_dirs=[sw_dir])
    assert m["missing_sw"] == [keys[1]] and len(m["epochs"]) == 1
