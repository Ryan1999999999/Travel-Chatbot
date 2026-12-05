"""Merge the sentence pools into one balanced annotation sheet.

Reads every *_pool.csv in data/interim (massive, madar, llm, manual, form...), keeps at most
--per-cell sentences per (language, subcategory), and writes data/interim/annotation_sheet.csv.
It also prints the cells that are below target, so you know what is still missing.

Usage:
    python scripts/build_annotation_sheet.py --interim-dir data/interim --per-cell 17

NOTE: the output contains MADAR sentences -> it must stay out of Git (see .gitignore).
"""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

LANGS = ["fr", "en", "msa", "tn_ar", "tn_lat"]
TAXONOMY = {
    "transport": ["vols", "train_bus_louage", "voiture_taxi"],
    "hebergement": ["recherche_hotel", "prix_disponibilite", "services_equipements"],
    "meteo_saison": ["meteo_prevision", "meilleure_periode", "climat_general"],
    "budget_change": ["taux_change", "cout_estime", "paiement_budget"],
    "destinations_activites": ["suggestion_destination", "activites_visites", "formalites_visa"],
}
SUBS = [s for subs in TAXONOMY.values() for s in subs]
# Real sentences first, then curated sources, then generated ones.
SOURCE_PRIORITY = {"form": 0, "manual": 1, "madar_tunis": 2, "madar_sfax": 2, "madar_msa": 2, "massive": 3, "llm": 4}
COLUMNS = ["id", "text", "lang", "category", "subcategory", "entities", "source", "group_id", "verified", "notes"]


def load_pools(interim: Path) -> list[dict]:
    rows = []
    for path in sorted(interim.glob("*_pool.csv")):
        with path.open(encoding="utf-8-sig") as f:
            part = list(csv.DictReader(f))
        print(f"loaded {len(part):5} rows from {path.name}")
        rows.extend(part)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    ap.add_argument("--out", type=Path, default=Path("data/interim/annotation_sheet.csv"))
    ap.add_argument("--per-cell", type=int, default=17, help="max sentences per (language, subcategory)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    rows = load_pools(args.interim_dir)
    seen_ids, cells, unlabeled_form = set(), defaultdict(list), []
    for r in rows:
        if r["id"] in seen_ids:
            continue
        seen_ids.add(r["id"])
        if r["source"] == "form" and r["subcategory"] not in SUBS:
            unlabeled_form.append(r)  # real answers are always kept, even before labelling
        elif r["lang"] in LANGS and r["subcategory"] in SUBS:
            cells[(r["lang"], r["subcategory"])].append(r)

    selected = []
    for key, items in cells.items():
        random.shuffle(items)
        items.sort(key=lambda r: SOURCE_PRIORITY.get(r["source"], 5))  # stable: keeps the shuffle within a source
        n_form = sum(r["source"] == "form" for r in items)
        selected.extend(items[: max(args.per_cell, n_form)])  # never drop real answers

    # Sort for annotation comfort: by language, then category, then subcategory.
    order = {s: i for i, s in enumerate(SUBS)}
    selected.sort(key=lambda r: (LANGS.index(r["lang"]), order[r["subcategory"]], r["id"]))
    selected = unlabeled_form + selected  # form answers to label come first
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in selected:
            w.writerow({**r, "notes": r.get("notes", "")})

    print(f"\nWrote {len(selected)} rows to {args.out} ({len(unlabeled_form)} form answers still need a subcategory)")
    print("\nPer language:", dict(Counter(r["lang"] for r in selected)))
    print("Per source:  ", dict(Counter(r["source"] for r in selected)))

    print(f"\nCells below target ({args.per_cell}):")
    missing = 0
    for lang in LANGS:
        for sub in SUBS:
            n = len([r for r in selected if r["lang"] == lang and r["subcategory"] == sub])
            if n < args.per_cell:
                missing += args.per_cell - n
                print(f"  {lang:6} {sub:24} {n:3} / {args.per_cell}")
    print(f"Total missing: {missing} sentences")


if __name__ == "__main__":
    main()
