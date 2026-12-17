# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["jwst==1.17.1"]
#
# [tool.uv]
# # Resolve every dependency as of jwst 1.17.1's era; newer crds/stdatamodels/drizzle break it.
# exclude-newer = "2025-02-15T00:00:00Z"
# ///
"""Build pixscale60 i2d mosaics on the fixed reference grid used by the mask files.

Mirrors ~/Luna/mosaic_template.ipynb (the "nosub" mosaics): Image3Pipeline with
assign_mtwcs, tweakreg, skymatch and source_catalog skipped, outlier detection
on, and resample (square kernel, pixfrac 1, ivm weights, NaN fill) onto the
reference WCS. Pinned to jwst 1.17.1 and CRDS context jwst_1322.pmap, matching
the existing mosaic_05451005001_F444W_modB_pixscale60_i2d.fits.

Caveat: that mosaic was built from JHAT-realigned (and likely 1/f-corrected)
exposures, not the plain *_tweakreg.fits files. Rebuilding it from the tweakreg
files gives the same grid but an astrometric offset of 25-78 mas (0.4-1.3 px)
and noise-level pixel differences, so the hand-made masks will not line up.
Feed this script the realigned exposures when the output must match the masks.

Runs in its own isolated environment (the dependency block above), so the
project's newer jwst is untouched:

    uv run scripts/make_i2d_mosaics.py \
        --inputs ~/Desktop/anger/ECHOW1-NIRCAM \
        --ref-wcs ~/casA_light_echos/ref_wcs_modB_60.asdf \
        --out data/i2d

One mosaic per visit, from that visit's *_tweakreg.fits exposures of the given
filter and module. Output: <out>/mosaic_<visit>_<filter>_mod<module>_pixscale<N>_i2d.fits
"""

from __future__ import annotations

import argparse
import os
import time
from collections import defaultdict
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--inputs", required=True, help="directory with *_tweakreg.fits exposures")
    p.add_argument("--ref-wcs", required=True, help="reference grid (gwcs in an .asdf file)")
    p.add_argument("--out", default="data/i2d", help="output directory (default: data/i2d)")
    p.add_argument("--filter", default="F444W")
    p.add_argument("--module", default="B")
    p.add_argument("--pixscale", type=int, default=60, help="mas; used for the product name and resample pixel_scale")
    p.add_argument("--visits", nargs="*", help="only these VISIT_IDs, e.g. 05451001001 (default: all found)")
    p.add_argument("--crds-context", default="jwst_1322.pmap")
    p.add_argument("--crds-path", default="~/crds_cache")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    # CRDS must be configured before jwst is imported.
    os.environ.setdefault("CRDS_PATH", os.path.expanduser(args.crds_path))
    os.environ.setdefault("CRDS_SERVER_URL", "https://jwst-crds.stsci.edu")
    os.environ["CRDS_CONTEXT"] = args.crds_context

    from astropy.io import fits
    from jwst.associations.asn_from_list import asn_from_list
    from jwst.associations.lib.rules_level3_base import DMS_Level3_Base
    from jwst.pipeline import Image3Pipeline

    ref_wcs = Path(args.ref_wcs).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[Path]] = defaultdict(list)
    for f in sorted(Path(args.inputs).expanduser().glob("*_tweakreg.fits")):
        h = fits.getheader(f, 0)
        if h["FILTER"].strip() == args.filter and h["MODULE"].strip() == args.module:
            groups[h["VISIT_ID"].strip()].append(f.resolve())
    if args.visits:
        missing = sorted(set(args.visits) - set(groups))
        if missing:
            raise SystemExit(f"No {args.filter} module {args.module} tweakreg files for visits {missing}")
        groups = {v: groups[v] for v in args.visits}
    if not groups:
        raise SystemExit(f"No {args.filter} module {args.module} *_tweakreg.fits in {args.inputs}")

    for visit, files in sorted(groups.items()):
        product = f"mosaic_{visit}_{args.filter}_mod{args.module}_pixscale{args.pixscale}"
        target = out / f"{product}_i2d.fits"
        if target.exists() and not args.overwrite:
            print(f"{product}: exists, skipped")
            continue
        print(f"{product}: {len(files)} exposures")
        t0 = time.time()

        asn_path = out / f"{product}_asn.json"
        rel = [os.path.relpath(f, out) for f in files]
        asn = asn_from_list(rel, rule=DMS_Level3_Base, product_name=product)
        asn_path.write_text(asn.dump(format="json")[1])

        steps = {
            "assign_mtwcs": {"skip": True},
            "tweakreg": {"skip": True},
            "skymatch": {"skip": True},
            "source_catalog": {"skip": True},
            "resample": {
                "pixfrac": 1.0,
                "kernel": "square",
                "pixel_scale": args.pixscale / 1000,
                "fillval": "indef",
                "weight_type": "ivm",
                "output_wcs": str(ref_wcs),
                "output_file": product,
                "save_results": True,
            },
        }
        Image3Pipeline.call(str(asn_path), steps=steps, output_dir=str(out))
        print(f"{product}: done in {time.time() - t0:.0f}s -> {target}")


if __name__ == "__main__":
    main()
