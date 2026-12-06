"""Module 4 (part 3) - travel preferences in a query: trip type, wanted kind of place, and the "food" topic.

    extract_preferences("win nemchi l chahr el 3sal fel sif? nheb blasa hedya 3al bhar")
    -> {"trip_types": ["honeymoon"], "tags": ["relax", "beach"], "food": False, "surfaces": [...]}

Same approach as places and dates: transparent multilingual keyword rules (fr, en, msa, Tunisian Arabic in both
scripts), matched on the normalized text with word boundaries, longest phrases first.
    trip_types  who / why: honeymoon, family, budget, adventure
    tags        what kind of place: beach, mountains, desert, culture, nature, relax, nightlife, shopping
                (the same tags as data/destinations.json, so they can be matched directly)
    food        the user asks about food / dishes ("chnowa akla mechhoura f torkya")
Known ambiguity: arabizi "sahra" is both "desert" (sa7ra) and "evening out" (sahriya); it is read as desert,
"sahriya / sahriyet" as nightlife.
Try: python -m src.trip "nheb nemchi m3a sghari l blasa rkhisa w hedya"
"""
import re

from src.places import normalize

TRIP_TYPES = {
    "honeymoon": ["lune de miel", "voyage de noces", "honeymoon", "honey moon", "chahr el 3sal", "chahr l3sal",
                  "chhar el 3sal", "shahr el 3asal", "chahr el asal", "شهر العسل", "شهر عسل", "romantique",
                  "romantic", "en amoureux", "couple", "mon mari", "ma femme", "my wife", "my husband", "rajli",
                  "mrati", "عروستي", "مرتي", "راجلي"],
    "family": ["en famille", "famille", "enfants", "family", "kids", "children", "m3a sghari", "m3a sghar",
               "lesghar", "sghari", "3ayelti", "3ayla", "el 3ayla", "العايلة", "العائلة", "الأطفال", "الاطفال",
               "الصغار", "صغاري"],
    "budget": ["pas cher", "pas chere", "petit budget", "economique", "cheap", "low budget", "on a budget",
               "rkhis", "rkhisa", "mich ghali", "mouch ghali", "moch ghalia", "رخيص", "رخيصة", "ميزانية صغيرة",
               "موش غالي"],
    "adventure": ["aventure", "adventure", "randonnee", "hiking", "trek", "trekking", "mughamra", "moghamra",
                  "مغامرة"],
}
TAGS = {
    "beach": ["plage", "plages", "beach", "beaches", "bord de mer", "seaside", "bhar", "b7ar", "ba7r", "el bhar",
              "البحر", "بحر", "شاطئ", "شط", "baignade", "swim", "swimming", "n3oum"],
    "mountains": ["montagne", "montagnes", "mountain", "mountains", "jbal", "jbel", "jbel", "الجبل", "جبال",
                  "ski"],
    "desert": ["desert", "sahara", "sahra", "sa7ra", "dunes", "oasis", "الصحراء", "صحراء", "الواحات"],
    "culture": ["culture", "culturel", "histoire", "historique", "musee", "musees", "monuments", "history",
                "historical", "museum", "museums", "heritage", "tarikh", "تاريخ", "ثقافة", "متحف", "آثار"],
    "nature": ["nature", "foret", "forest", "verdure", "green", "parc national", "national park", "tabi3a",
               "ghaba", "طبيعة", "غابة"],
    "relax": ["calme", "tranquille", "calm", "quiet", "relax", "relaxing", "detente", "repos", "peaceful",
              "hedi", "hedya", "hedia", "hadi", "rayha", "ra7a", "nertee7", "nertah", "راحة", "هادئ", "هادئة",
              "هادي", "هادية", "spa", "thalasso"],
    "nightlife": ["fete", "soiree", "soirees", "boite", "nightlife", "party", "clubbing", "sahriya", "sahriyet",
                  "سهرات", "سهرية"],
    "shopping": ["shopping", "souk", "souks", "achats", "boutiques", "تسوق", "تقضية"],
}
FOOD = ["plat", "plats", "cuisine", "gastronomie", "specialite", "specialites", "manger", "nourriture", "food",
        "dish", "dishes", "eat", "cuisine locale", "akla", "aklet", "makla", "mekla", "nekel", "nekoul", "mekletna",
        "أكلة", "اكلة", "ماكلة", "المأكولات", "الأكل", "الاكل", "الطبخ", "طبق", "أطباق"]


def _pattern(words):
    alts = sorted({normalize(w) for w in words}, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(a) for a in alts if a) + r")(?!\w)")


_TRIP = {k: _pattern(v) for k, v in TRIP_TYPES.items()}
# arabizi spellings vary too much for a list (chahr el 3sal, chehar la3ssal, chhar l3sal, chahr el asal...):
# "month" (ch[e]h[a]r / chhar / chahr / chehr) + optional article (el / l / la) + "honey" (3asal, 3ssal, 3sel...)
HONEYMOON_ARABIZI = re.compile(r"(?<!\w)(?:che?ha?r|chh?ar|chehr|shahr)\s*(?:el\s*|l\s*|la\s*)?(?:3|a)?s+[ae]?l(?!\w)")
_TAGS = {k: _pattern(v) for k, v in TAGS.items()}
_FOOD = _pattern(FOOD)


def extract_preferences(text: str) -> dict:
    t = normalize(text)
    out = {"trip_types": [], "tags": [], "food": False, "surfaces": []}
    m = HONEYMOON_ARABIZI.search(t)
    if m:
        out["trip_types"].append("honeymoon")
        out["surfaces"].append(m.group(0))
    for kind, table in (("trip_types", _TRIP), ("tags", _TAGS)):
        for name, pat in table.items():
            m = pat.search(t)
            if m and name not in out[kind]:
                out[kind].append(name)
                out["surfaces"].append(m.group(0))
    m = _FOOD.search(t)
    if m:
        out["food"] = True
        out["surfaces"].append(m.group(0))
    return out


if __name__ == "__main__":
    import sys
    text = " ".join(sys.argv[1:]) or "win nemchi l chahr el 3sal fel sif? nheb blasa hedya 3al bhar"
    print(text, "->", extract_preferences(text))
