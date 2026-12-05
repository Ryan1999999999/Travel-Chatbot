"""Collect NON-travel queries (out-of-domain) for module 2 (travel / non-travel filter).

The One-Class SVM is trained on travel queries only; these sentences are used to TEST that it rejects
what is not travel (alarms, music, cooking, email...). Source: MASSIVE intents unrelated to travel,
in fr / en / msa. Tunisian non-travel sentences come later (off-topic form answers, TUNIZI).

Usage:
    python scripts/prepare_ood.py --massive-dir data/raw/massive/1.1/data --out data/interim/ood_massive.csv
"""
import argparse
import csv
import json
import random
from pathlib import Path

LOCALES = {"fr-FR": "fr", "en-US": "en", "ar-SA": "msa"}

# Intents excluded because they are travel (already in the travel pool) or too close to travel to be
# a clean negative (calendar/time questions can be part of trip planning).
EXCLUDED = {
    "transport_ticket", "transport_query", "transport_taxi", "transport_traffic",
    "weather_query", "qa_currency", "recommendation_locations", "recommendation_events",
    "calendar_set", "calendar_query", "calendar_remove", "datetime_query", "datetime_convert",
    "general_quirky",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--massive-dir", type=Path, default=Path("data/raw/massive/1.1/data"))
    ap.add_argument("--out", type=Path, default=Path("data/interim/ood_massive.csv"))
    ap.add_argument("--per-intent", type=int, default=4, help="sentences kept per (intent, language)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    # Pick the SAME MASSIVE ids in the 3 languages, so translations share a group_id.
    by_lang = {}
    for locale, lang in LOCALES.items():
        with (args.massive_dir / f"{locale}.jsonl").open(encoding="utf-8") as f:
            by_lang[lang] = {ex["id"]: ex for ex in map(json.loads, f) if ex["intent"] not in EXCLUDED}
    common_ids = set.intersection(*(set(d) for d in by_lang.values()))
    ids_by_intent = {}
    for i in sorted(common_ids, key=int):
        ids_by_intent.setdefault(by_lang["en"][i]["intent"], []).append(i)

    rows = []
    for intent, ids in sorted(ids_by_intent.items()):
        for i in random.sample(ids, min(args.per_intent, len(ids))):
            for lang, data in by_lang.items():
                rows.append({"id": f"ood_massive_{lang}_{i}", "text": data[i]["utt"], "lang": lang,
                             "intent": intent, "source": "massive_ood", "group_id": f"ood_massive_{i}",
                             "label": "hors_voyage"})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    n_int = len(ids_by_intent)
    print(f"{n_int} non-travel intents x {args.per_intent} sentences x 3 languages -> {len(rows)} rows in {args.out}")
    en_rows = [r for r in rows if r["lang"] == "en"]
    print("examples:", *[f"  [{r['intent']}] {r['text']}" for r in en_rows[::max(1, len(en_rows) // 5)][:5]], sep="\n")


if __name__ == "__main__":
    main()