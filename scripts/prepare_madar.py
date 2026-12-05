"""Extract travel sentences matching our taxonomy from MADAR (Tunis, Sfax, MSA) into an annotation pool CSV.

MADAR covers general travel situations (restaurant, shopping, hotel...). We keep only sentences whose MSA
version matches keywords of one of our 15 subcategories, then take the Tunis/Sfax translations of the same
sentence (same sentID). Pre-labels are suggestions: verify them by hand.

Usage:
    python scripts/prepare_madar.py --madar-dir data/raw/madar --out data/interim/madar_pool.csv
"""
import argparse
import csv
import random
import re
from pathlib import Path

FILES = {"MSA": "msa", "Tunis": "tn_ar", "Sfax": "tn_ar"}

# Ordered rules: the first match wins, so specific rules come before generic ones.
# Keywords are written in MSA and normalized the same way as the text (see normalize()).
RULES = [
    ("budget_change", "taux_change", ["صرف", "عمله", "دولار", "يورو", "دينار", "الصراف"]),
    ("budget_change", "paiement_budget", ["بطاقه ائتمان", "بطاقه الائتمان", "نقدا", "الدفع", "ادفع", "شيك سياحي", "شيكات سياحيه"]),
    ("transport", "vols", ["طائره", "الطيران", "مطار", "رحله جويه", "رقم الرحله", "صعود"]),
    ("transport", "train_bus_louage", ["قطار", "حافله", "محطه", "باص", "الاتوبيس"]),
    ("transport", "voiture_taxi", ["تاكسي", "سياره اجره", "استئجار سياره", "سياره", "اجره"]),
    ("hebergement", "services_equipements", ["الافطار", "الفطور", "مسبح", "خدمه الغرف", "مكيف", "منشفه", "مناشف"]),
    ("hebergement", "prix_disponibilite", ["غرفه شاغره", "غرف شاغره", "حجز غرفه", "احجز غرفه", "سعر الغرفه", "الغرفه بكم", "لليله"]),
    ("hebergement", "recherche_hotel", ["فندق", "غرفه"]),
    ("meteo_saison", "meteo_prevision", ["الطقس", "طقس", "مطر", "ممطر", "حراره", "مشمس", "ثلج", "الجو"]),
    ("meteo_saison", "meilleure_periode", ["موسم", "فصل", "الصيف", "الشتاء", "الربيع", "الخريف"]),
    ("destinations_activites", "formalites_visa", ["جواز", "تاشيره", "الجمارك", "جمارك"]),
    ("destinations_activites", "activites_visites", ["متحف", "جوله", "زياره", "شاطئ", "معالم", "رحله سياحيه"]),
    ("destinations_activites", "suggestion_destination", ["تنصحني", "تنصح", "انصح", "اماكن", "سياحي"]),
    ("budget_change", "cout_estime", ["كم يكلف", "تكلفه", "كم سعر", "كم ثمن", "السعر"]),
]

DIACRITICS = re.compile(r"[ؗ-ًؚ-ْـ]")  # harakat + tatweel


def normalize(text: str) -> str:
    text = DIACRITICS.sub("", text)
    text = re.sub("[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", text).strip()


NORM_RULES = [(c, s, [normalize(k) for k in kws]) for c, s, kws in RULES]


def label(msa_sentence: str):
    t = normalize(msa_sentence)
    for cat, sub, kws in NORM_RULES:
        if any(k in t for k in kws):
            return cat, sub
    return None


def read_madar(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        return [r for r in reader if r.get("sent", "").strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--madar-dir", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--max-per-subcategory", type=int, default=40,
                    help="max number of MADAR sentence ids kept per subcategory")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)

    data = {}
    for city in FILES:
        path = args.madar_dir / f"MADAR.corpus.{city}.tsv"
        if path.exists():
            data[city] = read_madar(path)
        else:
            print(f"(skipped: {path} not found)")
    if "MSA" not in data:
        raise FileNotFoundError("MADAR.corpus.MSA.tsv is required (labels are computed on MSA)")

    # 1. Label each sentence id from its MSA version.
    labels = {}
    for r in data["MSA"]:
        lab = label(r["sent"])
        if lab:
            labels[r["sentID.BTEC"]] = lab

    # 2. Cap per subcategory (on ids, so all translations of a sentence stay together).
    ids_by_sub: dict[tuple, list[str]] = {}
    for sid, lab in labels.items():
        ids_by_sub.setdefault(lab, []).append(sid)
    kept = set()
    for lab, ids in sorted(ids_by_sub.items()):
        random.shuffle(ids)
        kept.update(ids[: args.max_per_subcategory])

    # 3. Emit one row per (city, sentence id), deduplicated.
    rows, seen = [], set()
    for city, lang in FILES.items():
        for r in data.get(city, []):
            sid = r["sentID.BTEC"]
            key = (city, sid)
            if sid not in kept or key in seen:
                continue
            seen.add(key)
            cat, sub = labels[sid]
            rows.append({
                "id": f"madar_{city.lower()}_{sid}",
                "text": r["sent"].strip(),
                "lang": lang,
                "category": cat,
                "subcategory": sub,
                "entities": "",
                "source": f"madar_{city.lower()}",
                "group_id": f"madar_{sid}",
                "verified": 0,
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"MSA sentences matching a rule: {len(labels)} / {len(data['MSA'])}")
    print(f"Wrote {len(rows)} rows to {args.out}")
    counts: dict[tuple, int] = {}
    for r in rows:
        k = (r["lang"], r["category"], r["subcategory"])
        counts[k] = counts.get(k, 0) + 1
    for (lang, cat, sub), n in sorted(counts.items()):
        print(f"  {lang:6} {cat:24} {sub:24} {n}")


if __name__ == "__main__":
    main()