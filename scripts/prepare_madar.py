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
    # v2: ambiguous single words replaced by phrases after a manual review of the v1 labels (about half were wrong).
    ("budget_change", "taux_change", ["سعر الصرف", "صرف", "تغيير العمله", "تغيير النقود", "العمله", "الصراف",
                                      "مكتب الصرافه", "تحويل العمله"]),
    ("budget_change", "paiement_budget", ["بطاقه ائتمان", "بطاقه الائتمان", "نقدا", "الدفع", "ادفع", "شيك سياحي",
                                          "شيكات سياحيه"]),
    ("transport", "vols", ["طائره", "الطيران", "مطار", "رحله جويه", "رقم الرحله", "صعود الطائره", "بوابه الصعود",
                           "تذكره طيران", "الخطوط الجويه"]),
    ("transport", "train_bus_louage", ["قطار", "حافله", "محطه", "باص", "الاتوبيس", "عربه نوم"]),
    ("transport", "voiture_taxi", ["تاكسي", "سياره اجره", "استئجار سياره", "سياره"]),
    ("hebergement", "services_equipements", ["الافطار", "الفطور", "مسبح", "خدمه الغرف", "مكيف", "منشفه", "مناشف"]),
    ("hebergement", "prix_disponibilite", ["غرفه شاغره", "غرف شاغره", "حجز غرفه", "احجز غرفه", "سعر الغرفه",
                                           "الغرفه بكم", "غرفه مزدوجه", "غرفه منفرده", "غرفه لهذه الليله"]),
    ("hebergement", "recherche_hotel", ["فندق رخيص", "افضل فندق", "ابحث عن فندق", "فندق قريب", "تنصحني بفندق",
                                        "فندق جيد", "اين يوجد فندق", "فنادق"]),
    ("meteo_saison", "climat_general", ["مناخ", "رطوبه", "رطب"]),
    ("meteo_saison", "meteo_prevision", ["الطقس", "طقس", "درجه الحراره", "مطر", "ممطر", "تمطر", "مشمس",
                                         "النشره الجويه", "توقعات الطقس", "ثلج", "عاصفه"]),
    ("meteo_saison", "meilleure_periode", ["افضل وقت", "احسن وقت", "افضل موسم", "افضل فصل", "موسم السياحه",
                                           "اي فصل", "اي موسم"]),
    ("destinations_activites", "formalites_visa", ["جواز", "تاشيره", "الجمارك", "جمارك"]),
    ("destinations_activites", "activites_visites", ["متحف", "جوله", "زياره", "شاطئ", "معالم", "رحله سياحيه"]),
    ("destinations_activites", "suggestion_destination", ["تنصحني", "تنصح", "انصح", "اماكن سياحيه", "مكان سياحي"]),
    ("budget_change", "cout_estime", ["كم يكلف", "كم تكلف", "تكلفه", "تكاليف"]),
]

DIACRITICS = re.compile(r"[ؗ-ًؚ-ْـ]")  # harakat + tatweel


def normalize(text: str) -> str:
    text = DIACRITICS.sub("", text)
    text = re.sub("[إأآا]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه")
    return re.sub(r"\s+", " ", text).strip()


NORM_RULES = [(c, s, [normalize(k) for k in kws]) for c, s, kws in RULES]


# Whole-word matching. v1 used substring search ("k in t"), which matched الجو inside الجوية (air) / الجولة (tour)
# / الجولف (golf), فصل inside منفصلة (separately)... and mislabelled about half of the MADAR sentences.
PREFIXES = ("وال", "فال", "بال", "كال", "لل", "ال", "و", "ف", "ب", "ل", "ك")   # conjunctions, prepositions, article
SUFFIXES = ("", "ه", "ها", "هم", "هن", "كم", "كن", "نا", "ي", "ك", "ات", "ين", "ون", "ان", "تي", "تك", "ته", "تها")


def _stems(token: str) -> set:
    """The token and the token without one leading clitic group (keeps at least 2 letters)."""
    out = {token}
    for p in PREFIXES:
        if token.startswith(p) and len(token) - len(p) >= 2:
            out.add(token[len(p):])
    return out


def _forms(kw_stem: str) -> list:
    """A final ة (normalized ه) becomes ت before a pronoun: رحلة -> رحلتك."""
    return [kw_stem, kw_stem[:-1] + "ت"] if kw_stem.endswith("ه") else [kw_stem]


def _token_matches(token: str, kw_stem: str) -> bool:
    for st in _stems(token):
        for form in _forms(kw_stem):
            rest = st[len(form):] if st.startswith(form) else None
            if rest is not None and (rest in SUFFIXES if form == kw_stem else rest in SUFFIXES[1:]):
                return True
    return False


def _word_match(kw_tokens: list, tokens: list) -> bool:
    """kw_tokens appear as consecutive whole words (clitic prefixes and pronoun suffixes allowed)."""
    kw_stems = [min(_stems(k), key=len) for k in kw_tokens]
    for i in range(len(tokens) - len(kw_tokens) + 1):
        if all(_token_matches(tokens[i + j], ks) for j, ks in enumerate(kw_stems)):
            return True
    return False


def label(msa_sentence: str):
    tokens = re.findall(r"\w+", normalize(msa_sentence))
    for cat, sub, kws in NORM_RULES:
        if any(_word_match(k.split(), tokens) for k in kws):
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
