"""Split the annotated sheet into train / val / test without leakage.

- Rows sharing a group_id (translations of one sentence, all answers of one form respondent)
  always land in the same split.
- Form answers (real user queries) go to test by default: the test set measures real-world performance.
- Rows labelled hors_voyage are NOT travel: they are written to ood_form.csv (non-travel negatives for module 2)
  instead of the travel splits.
- The rest is split ~72 / 14 / 14, stratified by language, with StratifiedGroupKFold.

Usage:
    python scripts/make_splits.py --sheet data/interim/annotation_sheet.csv --out-dir data/processed

NOTE: outputs contain MADAR sentences -> keep data/processed/*.csv out of Git.
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", type=Path, default=Path("data/interim/annotation_sheet.csv"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--form-to-test", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--verified-only", action="store_true", help="keep only rows with verified = 1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.sheet, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    if args.verified_only:
        df = df[df["verified"].str.strip() == "1"].reset_index(drop=True)
    print(f"{len(df)} rows ({(df['verified'].str.strip() == '1').sum()} verified)")

    # Non-travel rows -> separate file for module 2, never in the travel splits.
    is_ood = df["category"].eq("hors_voyage") | df["subcategory"].eq("hors_voyage")
    ood = df[is_ood].assign(source=lambda d: d["source"] + "_ood", label="hors_voyage", keep="1")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ood.to_csv(args.out_dir / "ood_form.csv", index=False, encoding="utf-8-sig")
    print(f"{len(ood)} hors_voyage rows -> {args.out_dir / 'ood_form.csv'}")
    df = df[~is_ood].reset_index(drop=True)

    is_form = df["source"].eq("form") if args.form_to_test else pd.Series(False, index=df.index)
    rest = df[~is_form].reset_index(drop=True)

    # 7 folds -> 1 fold test, 1 fold val, 5 folds train (~72/14/14), groups never split.
    sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=args.seed)
    folds = list(sgkf.split(rest, y=rest["lang"], groups=rest["group_id"]))
    test_idx, val_idx = folds[0][1], folds[1][1]
    rest["split"] = "train"
    rest.loc[val_idx, "split"] = "val"
    rest.loc[test_idx, "split"] = "test"

    form = df[is_form].copy()
    form["split"] = "test"
    out = pd.concat([rest, form], ignore_index=True)

    # Sanity check: no group in two splits.
    leaks = out.groupby("group_id")["split"].nunique()
    assert (leaks == 1).all(), f"leakage in groups: {list(leaks[leaks > 1].index)[:5]}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for name in ["train", "val", "test"]:
        part = out[out["split"] == name].drop(columns="split")
        part.to_csv(args.out_dir / f"{name}.csv", index=False, encoding="utf-8-sig")

    print(pd.crosstab(out["lang"], out["split"], margins=True)[["train", "val", "test", "All"]])
    print("\nNo group appears in two splits. Files written to", args.out_dir)


if __name__ == "__main__":
    main()
