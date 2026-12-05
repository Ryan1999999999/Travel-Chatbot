"""Out-of-scope sentences from MADAR (Tunis + MSA): tourist situations that are NOT travel-agency questions
(restaurant, shopping, health, small talk...). They are "hard negatives" for module 2: same tourist context,
but nothing the chatbot should answer.

Candidates = MADAR sentences that matched NONE of the keyword rules of prepare_madar.py. Keyword rules miss
some in-scope sentences, so the output has a `keep` column: REVIEW IT before using the file
(set keep=0 for any sentence a travel agency chatbot should actually answer).

Usage:
    python scripts/prepare_ood_madar.py --madar-dir data/raw/madar --n 120
Output: data/interim/ood_madar.csv  (MADAR-derived: keep it out of Git)
"""
import argparse
import csv
import importlib.util
import random
from pathlib import Path

# Reuse the exact keyword rules and reader of prepare_madar.py, so "unmatched" means the same thing.
_spec = importlib.util.spec_from_file_location("prepare_madar", Path(__file__).with_name("prepare_madar.py"))
pm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pm)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--madar-dir", type=Path, default=Path("data/raw/madar"))
    ap.add_argument("--out", type=Path, default=Path("data/interim/ood_madar.csv"))
    ap.add_argument("--n", type=int, default=120, help="number of MADAR sentence ids (each gives a Tunis + an MSA row)")
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    msa = {r["sentID.BTEC"]: r["sent"].strip() for r in pm.read_madar(args.madar_dir / "MADAR.corpus.MSA.tsv")}
    tunis = {r["sentID.BTEC"]: r["sent"].strip() for r in pm.read_madar(args.madar_dir / "MADAR.corpus.Tunis.tsv")}
    candidates = sorted(sid for sid in msa.keys() & tunis.keys()
                        if pm.label(msa[sid]) is None and len(msa[sid].split()) >= args.min_words)
    picked = random.Random(args.seed).sample(candidates, min(args.n, len(candidates)))

    rows = []
    for sid in sorted(picked, key=int):
        for lang, text, city in (("tn_ar", tunis[sid], "tunis"), ("msa", msa[sid], "msa")):
            rows.append({"id": f"ood_madar_{city}_{sid}", "text": text, "lang": lang, "intent": "",
                         "source": "madar_ood", "group_id": f"madar_ood_{sid}", "label": "hors_voyage", "keep": 1})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(candidates)} unmatched MADAR sentences -> sampled {len(picked)} -> {len(rows)} rows in {args.out}")
    print("REVIEW: open the file, set keep=0 on rows a travel-agency chatbot should answer (both rows of a group_id).")


if __name__ == "__main__":
    main()
