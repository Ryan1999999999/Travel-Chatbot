"""Extract travel-related utterances from MASSIVE (fr-FR, en-US, ar-SA) into an annotation pool CSV.

Usage:
    python scripts/prepare_massive.py --massive-dir data/raw/massive/1.1/data --out data/interim/massive_pool.csv
"""
import argparse
import csv
import json
import random
from pathlib import Path

LOCALES = {"fr-FR": "fr", "en-US": "en", "ar-SA": "msa"}

# MASSIVE intent -> suggested (category, subcategory) for pre-labelling. Always review by hand.
INTENT_MAP = {
    "transport_ticket": ("transport", "vols"),
    "transport_query": ("transport", "train_bus_louage"),
    "transport_taxi": ("transport", "voiture_taxi"),
    "transport_traffic": ("transport", "voiture_taxi"),
    "weather_query": ("meteo_saison", "meteo_prevision"),
    "qa_currency": ("budget_change", "taux_change"),
    "recommendation_locations": ("destinations_activites", "suggestion_destination"),
    "recommendation_events": ("destinations_activites", "activites_visites"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--massive-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-per-intent", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    rows = []
    for locale, lang in LOCALES.items():
        path = args.massive_dir / f"{locale}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - check --massive-dir")
        by_intent = {}
        with path.open(encoding="utf-8") as f:
            for line in f:
                ex = json.loads(line)
                if ex["intent"] in INTENT_MAP:
                    by_intent.setdefault(ex["intent"], []).append(ex)
        for intent, exs in sorted(by_intent.items()):
            random.shuffle(exs)
            for ex in exs[: args.max_per_intent]:
                cat, sub = INTENT_MAP[intent]
                rows.append({
                    "id": f"massive_{lang}_{ex['id']}",
                    "text": ex["utt"],
                    "lang": lang,
                    "category": cat,
                    "subcategory": sub,
                    "entities": "",
                    "source": "massive",
                    "group_id": f"massive_{ex['id']}",
                    "verified": 0,
                })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    counts = {}
    for r in rows:
        counts[(r["lang"], r["category"])] = counts.get((r["lang"], r["category"]), 0) + 1
    print(f"Wrote {len(rows)} rows to {args.out}")
    for (lang, cat), n in sorted(counts.items()):
        print(f"  {lang:4} {cat:24} {n}")


if __name__ == "__main__":
    main()
