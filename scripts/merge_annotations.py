"""Carry human-verified annotations over to a rebuilt annotation sheet.

When a pool is regenerated (e.g. MADAR after fixing its keyword rules), the sheet is rebuilt from scratch with
build_annotation_sheet.py. This script copies back every row a human verified (verified = 1) from the old sheet,
matched by id, so no manual work is lost. Rows of the rebuilt sheet that were never verified keep their new labels.

Usage:
    python scripts/merge_annotations.py --old data/interim/annotation_sheet_done.csv \
        --new data/interim/annotation_sheet.csv --out data/interim/annotation_sheet_v2.csv
"""
import argparse
from pathlib import Path

import pandas as pd

KEEP = ["text", "lang", "category", "subcategory", "entities", "verified", "notes"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", type=Path, required=True, help="previous sheet, with human annotations")
    ap.add_argument("--new", type=Path, required=True, help="sheet rebuilt by build_annotation_sheet.py")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    read = lambda p: pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    old, new = read(args.old), read(args.new)
    verified = old[old["verified"].str.strip() == "1"].set_index("id")
    new = new.set_index("id")

    carried = new.index.intersection(verified.index)
    for col in KEEP:
        if col in verified.columns:
            new.loc[carried, col] = verified.loc[carried, col]
    lost = verified.index.difference(new.index)

    old_madar = old[old["source"].str.startswith("madar")]
    new_madar = new[new["source"].str.startswith("madar")]
    same = old_madar.set_index("id").index.intersection(new_madar.index)
    relabelled = (old_madar.set_index("id").loc[same, "subcategory"] != new_madar.loc[same, "subcategory"]).sum()

    new.reset_index().to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"verified rows carried over: {len(carried)} / {len(verified)}"
          + (f"  (NOT in the new sheet: {list(lost)[:5]})" if len(lost) else ""))
    print(f"MADAR rows: {len(old_madar)} before -> {len(new_madar)} now | kept {len(same)} "
          f"(relabelled {relabelled}) | removed {len(old_madar) - len(same)} | added {len(new_madar) - len(same)}")
    print(f"written {len(new)} rows to {args.out}")


if __name__ == "__main__":
    main()
