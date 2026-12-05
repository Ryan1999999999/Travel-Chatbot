"""Convert the Google Form answers (CSV export) into data/interim/form_pool.csv.

In Google Sheets: File > Download > Comma-separated values (.csv), save it as data/raw/form_responses.csv.

Usage:
    python scripts/prepare_form.py --csv data/raw/form_responses.csv --out data/interim/form_pool.csv

- category comes from the form question (one question per category); subcategory is left empty:
  you assign it during annotation.
- lang is guessed from the script: mostly Arabic letters -> tn_ar, otherwise tn_lat. Sentences mixing
  both scripts get notes=mixed_script (useful for the error analysis). Check every guess.
- group_id = one id per respondent, so all sentences of one person stay in the same split
  (otherwise the model could learn a person's writing style in train and be tested on it).
"""
import argparse
import csv
import re
from pathlib import Path

# keyword in the question header -> category
QUESTION_TO_CATEGORY = {
    "transport": "transport",
    "hotel": "hebergement",
    "weather": "meteo_saison",
    "money": "budget_change",
    "where to go": "destinations_activites",
    "anything else": "",  # free question: category assigned during annotation
}
ARABIC = re.compile(r"[؀-ۿ]")
LATIN = re.compile(r"[A-Za-z]")


def guess_lang(text: str) -> tuple[str, str]:
    n_ar, n_lat = len(ARABIC.findall(text)), len(LATIN.findall(text))
    lang = "tn_ar" if n_ar > n_lat else "tn_lat"
    mixed = n_ar > 0 and n_lat > 0 and min(n_ar, n_lat) / (n_ar + n_lat) >= 0.15
    return lang, "mixed_script" if mixed else ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("data/interim/form_pool.csv"))
    args = ap.parse_args()

    with args.csv.open(encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        header = next(reader)
        answers = list(reader)

    col_cat = {}
    for j, h in enumerate(header):
        for key, cat in QUESTION_TO_CATEGORY.items():
            if key in h.lower():
                col_cat[j] = cat
    print("Questions used:", {header[j].strip()[:40]: c or "(free)" for j, c in col_cat.items()})

    rows = []
    for r_idx, answer in enumerate(answers, 1):
        for j, cat in col_cat.items():
            if j >= len(answer):
                continue
            # a cell may contain several questions, one per line
            for k, sent in enumerate(s.strip() for s in answer[j].splitlines()):
                if len(sent) < 3:
                    continue
                lang, note = guess_lang(sent)
                rows.append({
                    "id": f"form_r{r_idx:03d}_q{j}_{k}",
                    "text": sent,
                    "lang": lang,
                    "category": cat,
                    "subcategory": "",
                    "entities": "",
                    "source": "form",
                    "group_id": f"form_r{r_idx:03d}",
                    "verified": 0,
                    "notes": note,
                })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_mixed = sum(r["notes"] == "mixed_script" for r in rows)
    print(f"{len(answers)} respondents -> {len(rows)} sentences written to {args.out} ({n_mixed} mixed-script)")


if __name__ == "__main__":
    main()
