"""Command line: build the training cache.

    uv run python -m starscreen.prepare \
        --masks ~/Downloads/iter7_infills \
        --i2d ~/Downloads --i2d "~/Desktop/Mab quarantine" \
        --out data/cache
"""

from __future__ import annotations

import argparse
import json
import logging

from .data import prepare_dataset


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--masks", required=True, help="directory of infill/mask FITS files")
    p.add_argument("--i2d", required=True, action="append", help="directory searched recursively for *_i2d.fits (repeatable)")
    p.add_argument("--out", default="data/cache", help="cache directory (default: data/cache)")
    p.add_argument("--field-map", help="JSON file mapping epoch key -> field name, overriding WCS grouping")
    p.add_argument("--stretch", type=float, default=5.0, help="asinh softening, in units of the MAD sigma")
    p.add_argument("--overwrite", action="store_true", help="reprocess epochs that are already cached")
    p.add_argument("--sw", action="append",
                   help="directory of SW mosaics registered onto the LW grid (python -m starscreen.register); "
                        "adds SW input channels (repeatable)")
    p.add_argument("--sw-filter", default="F200W")
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    field_map = json.load(open(args.field_map)) if args.field_map else None
    m = prepare_dataset(args.masks, args.i2d, args.out, field_map, args.stretch, args.overwrite, args.sw, args.sw_filter)

    print(f"\n{len(m['epochs'])} epochs in {len(m['fields'])} field(s) -> {args.out}")
    for field, keys in m["fields"].items():
        print(f"  {field}: {len(keys)} epochs")
    print(f"input channels: {', '.join(m['input_channels'])}")
    if m.get("missing_sw"):
        print(f"{len(m['missing_sw'])} epoch(s) skipped, no {m['sw_filter']} mosaic: {', '.join(m['missing_sw'])}")
    if m["missing_i2d"]:
        print(f"{len(m['missing_i2d'])} mask file(s) skipped, no matching i2d:")
        for k in m["missing_i2d"]:
            print(f"  {k}")


if __name__ == "__main__":
    main()
