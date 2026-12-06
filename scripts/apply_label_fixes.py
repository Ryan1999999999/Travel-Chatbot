"""Apply the reviewed label corrections (data/interim/label_fixes.csv) to the annotation sheet AND to the splits.

Why both
    annotation_sheet_v2.csv is the source of truth (make_splits.py rebuilds the splits from it), so a fix written only
    in data/processed would be lost at the next rebuild. But rebuilding the splits after removing rows would move
    other rows between train / val / test, and the before / after comparison would no longer be on the same test set.
    So the fixes are written in the sheet AND patched in place in train / val / test: every other row stays where it is.

What a fix does
    new_subcategory = one of the 15 subcategories -> subcategory and category updated (category from the taxonomy)
    new_subcategory = hors_voyage                 -> the row is not travel: removed from train / val / test and
                                                     appended to ood_form.csv (non-travel examples for module 2),
                                                     exactly what make_splits.py does with hors_voyage rows
    Fixed rows get verified = 1 and a note "fix: <reason>".

Where the fixes come from
    The 39 test queries that BOTH the classifier and the LLM got wrong (reports/llm_category_cascade.txt), reviewed one
    by one with the definitions of the LLM prompt (src/llm.py CATEGORY_PROMPT). 16 rows changed (incl. translations of
    the same sentence), the others kept (label right, both models wrong) or flagged as ambiguous. Caveat for the
    report: only rows where both models failed were reviewed, so wrong labels that a model "agreed" with were not,
    and the fixed scores are slightly optimistic. Report both the before and after numbers.

Usage (from the project root; safe to run twice, a backup is written once before the first change):
    python scripts/apply_label_fixes.py            # apply
    python scripts/apply_label_fixes.py --dry-run  # show what would change
"""
import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_category import CAT_OF  # noqa: E402

FIXES = Path("data/interim/label_fixes.csv")
SHEET = Path("data/interim/annotation_sheet_v2.csv")
SPLITS = [Path(f"data/processed/{s}.csv") for s in ("train", "val", "test")]
OOD = Path("data/processed/ood_form.csv")


def read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def backup(p: Path) -> None:
    b = p.with_name(p.stem + ".before_fixes" + p.suffix)
    if not b.exists():
        shutil.copy2(p, b)
        print(f"  backup: {b}")


def patch(df: pd.DataFrame, fixes: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Returns (rows kept with labels fixed, hors_voyage rows taken out, number of relabelled rows)."""
    df = df.copy()
    fx = fixes.set_index("id")
    hit = df["id"].isin(fx.index)
    relabelled = 0
    for i in df.index[hit]:
        if df.at[i, "subcategory"] == fx.at[df.at[i, "id"], "new_subcategory"]:
            continue                                   # already fixed (script run twice)
        new, reason = fx.at[df.at[i, "id"], "new_subcategory"], fx.at[df.at[i, "id"], "reason"]
        df.at[i, "subcategory"] = new
        df.at[i, "category"] = "hors_voyage" if new == "hors_voyage" else CAT_OF[new]
        df.at[i, "verified"] = "1"
        note = f"fix: {reason}"
        df.at[i, "notes"] = note if not df.at[i, "notes"] else f"{df.at[i, 'notes']} | {note}"
        relabelled += new != "hors_voyage"
    out = df["subcategory"].eq("hors_voyage") & hit
    return df[~out].reset_index(drop=True), df[out].reset_index(drop=True), relabelled


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    fixes = read(FIXES)
    bad = set(fixes["new_subcategory"]) - set(CAT_OF) - {"hors_voyage"}
    assert not bad, f"unknown subcategories in {FIXES}: {bad}"
    assert fixes["id"].is_unique, "an id appears twice in label_fixes.csv"
    print(f"{len(fixes)} fixes in {FIXES}")

    # 1. annotation sheet (source of truth): relabel, hors_voyage rows stay in the sheet with that label
    sheet = read(SHEET)
    missing = set(fixes["id"]) - set(sheet["id"])
    if missing:
        print(f"  warning: {len(missing)} ids not in {SHEET}: {sorted(missing)[:5]}")
    todo = fixes[fixes["id"].isin(sheet["id"])]
    already = sheet.set_index("id").loc[todo["id"], "subcategory"].eq(todo.set_index("id")["new_subcategory"])
    print(f"  {SHEET}: {(~already).sum()} rows to change ({already.sum()} already fixed)")
    kept, out, _ = patch(sheet, todo)
    sheet_fixed = pd.concat([kept, out]).set_index("id").loc[sheet["id"]].reset_index()   # original row order

    # 2. splits, patched in place (no row moves between splits)
    new_splits, taken_out = {}, []
    for p in SPLITS:
        df = read(p)
        kept, out, n_rel = patch(df, fixes)
        new_splits[p] = kept
        taken_out.append(out)
        print(f"  {p}: {n_rel} relabelled, {len(out)} hors_voyage removed ({len(df)} -> {len(kept)} rows)")
    out = pd.concat(taken_out, ignore_index=True)

    if args.dry_run:
        print("dry run: nothing written")
        return
    for p in [SHEET, *SPLITS, OOD]:
        backup(p)
    sheet_fixed.to_csv(SHEET, index=False, encoding="utf-8-sig")
    for p, df in new_splits.items():
        df.to_csv(p, index=False, encoding="utf-8-sig")
    if len(out):
        ood = read(OOD)
        out = out.assign(source=out["source"] + "_ood", label="hors_voyage", keep="1")
        out = out[~out["id"].isin(ood["id"])]
        pd.concat([ood, out], ignore_index=True).to_csv(OOD, index=False, encoding="utf-8-sig")
        print(f"  {OOD}: +{len(out)} non-travel rows")
    print("done. Next: python scripts/llm_category_cascade.py --prompt v2")


if __name__ == "__main__":
    main()
