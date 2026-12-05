"""Non-travel Tunisian Arabizi sentences from TUNIZI (YouTube comments: sports, politics, TV shows...) for module 2.

Why: in our training data every Arabizi sentence is about travel, so the filter learned "Arabizi => travel"
and accepted real Tunisian off-topic messages (25 % rejected at best). Adding real Arabizi negatives tests
that hypothesis. Form answers stay in test only.

Download TUNIZI from Zenodo (https://zenodo.org/record/4275240), extract it into data/raw/tunizi/, then:
    python scripts/prepare_ood_tunizi.py --n 300
Output: data/interim/ood_tunizi.csv. The file format is detected automatically (csv / tsv / txt, any column
names): the text column is the one with the longest average content.
Sentences mentioning travel words are dropped, so a comment about a trip is never used as a negative.
"""
import argparse
import csv
import io
import random
import re
from pathlib import Path

TRAVEL_WORDS = re.compile(
    r"(?<![a-z])(hotel|hôtel|otel|vol|tayara|tiyara|avion|matar|aeroport|aéroport|safra|sfar|nsafer|voyage|visa|viza|"
    r"passeport|passport|louage|taxi|bus|car|train|metro|plage|b7ar|bhar|chambre|reservation|réservation|"
    r"vacance|vacances|3otla|sahra|djerba|jerba|hammamet|sousse|tabarka|tozeur|euro|dinar|change)(?![a-z])",
    re.I)


def read_any(path: Path) -> list[list[str]]:
    raw = path.read_bytes().decode("utf-8-sig", errors="replace")
    sample = raw[:5000]
    delim = "\t" if sample.count("\t") > sample.count(";") and sample.count("\t") > sample.count(",") else \
        (";" if sample.count(";") > sample.count(",") else ",")
    if path.suffix == ".txt" and not any(d in sample for d in ("\t", ";")):
        return [[line] for line in raw.splitlines() if line.strip()]
    return [row for row in csv.reader(io.StringIO(raw), delimiter=delim) if row]


def text_column(rows: list[list[str]]) -> int:
    width = max(len(r) for r in rows[:200])
    def avg_len(j):
        vals = [r[j] for r in rows[1:200] if j < len(r)]
        letters = [sum(c.isalpha() for c in v) for v in vals]
        return sum(letters) / max(len(letters), 1)
    return max(range(width), key=avg_len)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tunizi-dir", type=Path, default=Path("data/raw/tunizi"))
    ap.add_argument("--out", type=Path, default=Path("data/interim/ood_tunizi.csv"))
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--min-words", type=int, default=3)
    ap.add_argument("--max-words", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    files = [p for p in args.tunizi_dir.rglob("*") if p.suffix.lower() in (".csv", ".tsv", ".txt") and p.is_file()]
    if not files:
        raise SystemExit(f"no .csv/.tsv/.txt file under {args.tunizi_dir} - extract the Zenodo archive there")

    sentences, dropped_travel = set(), 0
    for path in files:
        rows = read_any(path)
        if len(rows) < 2:
            continue
        j = text_column(rows)
        print(f"{path.name}: {len(rows)} rows, text column {j}: e.g. {rows[1][j][:60]!r}")
        for r in rows[1:]:
            if j >= len(r):
                continue
            t = re.sub(r"\s+", " ", r[j]).strip()
            n_words = len(t.split())
            if not (args.min_words <= n_words <= args.max_words) or re.search(r"[؀-ۿ]", t):
                continue
            if TRAVEL_WORDS.search(t):
                dropped_travel += 1
                continue
            sentences.add(t)

    picked = random.Random(args.seed).sample(sorted(sentences), min(args.n, len(sentences)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "text", "lang", "intent", "source", "group_id", "label", "keep"])
        w.writeheader()
        for i, t in enumerate(picked):
            w.writerow({"id": f"ood_tunizi_{i:04d}", "text": t, "lang": "tn_lat", "intent": "", "source": "tunizi_ood",
                        "group_id": f"tunizi_{i:04d}", "label": "hors_voyage", "keep": 1})
    print(f"\n{len(sentences)} usable sentences ({dropped_travel} dropped for travel words) -> {len(picked)} in {args.out}")
    print("Examples:", *[f"  {t}" for t in picked[:5]], sep="\n")


if __name__ == "__main__":
    main()
