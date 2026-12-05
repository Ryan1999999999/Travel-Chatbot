"""Module 4 (part 1) - find places in a query and map every spelling to one canonical place.

    find_places("9adech el lila f hotel f soussa?")
    -> [{"surface": "soussa", "name": "Sousse", "country": "TN", "kind": "city", "match": "exact", ...}]

How it works:
  1. normalize the text (lowercase, no accents, Arabic letter variants unified, punctuation removed);
  2. look for known variants, longest first (3 words, then 2, then 1);
  3. if a word is glued to a preposition ("ldjerba", "fsousse", "بجربة"), strip it and retry;
  4. last resort: fuzzy match (difflib) for words of 5+ letters that are close to a known variant.
The canonical name + country code are then sent to the geocoder (src/apis.py), never the raw user text.

Check that every place is found by the geocoder:
    python -m src.places --check
Try a sentence:
    python -m src.places "nheb nemchi l touzer w ba3d l jandouba"
"""
import difflib
import re
import unicodedata

# canonical name, ISO country code, kind, variants (any script; normalized automatically).
# kind "country": weather questions use `weather_city` instead (a country has no single weather).
# `coords` (lat, lon): for places the Open-Meteo geocoder does not know; geocoding is then skipped.
# `ambiguous`: the word can also mean something else; the chatbot may ask for confirmation.
PLACES = [
    # ---- Tunisia
    {"name": "Tunis", "country": "TN", "kind": "city", "ambiguous": "also means Tunisia in dialect",
     "variants": ["tunis", "tounes", "tones", "tonis", "tunes", "تونس", "تونس العاصمة"]},
    {"name": "Sousse", "country": "TN", "kind": "city",
     "variants": ["sousse", "soussa", "sousa", "susa", "souse", "سوسة"]},
    {"name": "Sfax", "country": "TN", "kind": "city", "variants": ["sfax", "sfaks", "safaks", "صفاقس"]},
    {"name": "Djerba", "country": "TN", "kind": "city",
     "geocode_name": "Houmt Souk", "variants": ["djerba", "jerba", "jarba", "djarba", "جربة", "houmt souk", "حومة السوق"]},
    {"name": "Tozeur", "country": "TN", "kind": "city", "variants": ["tozeur", "touzer", "tozer", "tuzer", "توزر"]},
    {"name": "Tabarka", "country": "TN", "kind": "city", "variants": ["tabarka", "tbarka", "طبرقة"]},
    {"name": "Aïn Draham", "country": "TN", "kind": "city", "coords": (36.78, 8.69),  # unknown to the geocoder
     "variants": ["ain draham", "ain drahem", "ain drahim", "3in draham", "3in drahem", "aindraham", "عين دراهم"]},
    {"name": "Hammamet", "country": "TN", "kind": "city",
     "variants": ["hammamet", "hamamet", "7ammamet", "hmamet", "7mamet", "الحمامات"]},
    {"name": "Nabeul", "country": "TN", "kind": "city", "variants": ["nabeul", "nabel", "nabil", "نابل"]},
    {"name": "Monastir", "country": "TN", "kind": "city", "variants": ["monastir", "mestir", "el mestir", "المنستير"]},
    {"name": "Mahdia", "country": "TN", "kind": "city", "variants": ["mahdia", "mehdia", "ma7dia", "المهدية"]},
    {"name": "Kairouan", "country": "TN", "kind": "city",
     "variants": ["kairouan", "kairaouan", "qairouan", "kirwan", "9irwan", "l9irwan", "القيروان"]},
    {"name": "Bizerte", "country": "TN", "kind": "city",
     "variants": ["bizerte", "bizerta", "benzart", "binzart", "bnzart", "بنزرت"]},
    {"name": "Gabès", "country": "TN", "kind": "city", "variants": ["gabes", "9abes", "qabes", "gabis", "قابس"]},
    {"name": "Gafsa", "country": "TN", "kind": "city", "variants": ["gafsa", "9afsa", "qafsa", "قفصة"]},
    {"name": "Jendouba", "country": "TN", "kind": "city", "variants": ["jendouba", "jandouba", "jendoba", "جندوبة"]},
    {"name": "Douz", "country": "TN", "kind": "city", "variants": ["douz", "دوز"]},
    {"name": "Kélibia", "country": "TN", "kind": "city", "variants": ["kelibia", "klibia", "9libia", "قليبية"]},
    {"name": "Sidi Bou Saïd", "country": "TN", "kind": "city",
     "variants": ["sidi bou said", "sidi bousaid", "sidibousaid", "sidi bou sa3id", "سيدي بوسعيد"]},
    {"name": "Carthage", "country": "TN", "kind": "city", "variants": ["carthage", "kartaj", "9artaj", "قرطاج"]},
    {"name": "La Marsa", "country": "TN", "kind": "city", "variants": ["la marsa", "marsa", "el marsa", "المرسى"]},
    {"name": "Matmata", "country": "TN", "kind": "city", "variants": ["matmata", "مطماطة"]},
    {"name": "Tataouine", "country": "TN", "kind": "city", "variants": ["tataouine", "tatawin", "tataween", "تطاوين"]},
    {"name": "Zarzis", "country": "TN", "kind": "city", "variants": ["zarzis", "jarjis", "جرجيس"]},
    {"name": "Kébili", "country": "TN", "kind": "city", "variants": ["kebili", "gbelli", "9bili", "قبلي"]},
    {"name": "Béja", "country": "TN", "kind": "city", "variants": ["beja", "baja", "باجة"]},
    {"name": "Le Kef", "country": "TN", "kind": "city", "variants": ["le kef", "el kef", "kef", "الكاف"]},
    {"name": "Kasserine", "country": "TN", "kind": "city", "variants": ["kasserine", "gasrin", "9asrin", "القصرين"]},
    {"name": "Médenine", "country": "TN", "kind": "city", "variants": ["medenine", "mednine", "مدنين"]},
    {"name": "Zaghouan", "country": "TN", "kind": "city", "variants": ["zaghouan", "zaghwan", "زغوان"]},
    {"name": "Ksar Ghilane", "country": "TN", "kind": "city", "coords": (32.99, 9.64),  # unknown to the geocoder
     "variants": ["ksar ghilane", "ksar ghilan", "قصر غيلان"]},
    {"name": "El Jem", "country": "TN", "kind": "city", "variants": ["el jem", "eljem", "الجم"]},
    {"name": "Enfidha", "country": "TN", "kind": "city", "variants": ["enfidha", "enfida", "nfidha", "النفيضة"]},
    {"name": "Ariana", "country": "TN", "kind": "city", "variants": ["ariana", "aryana", "أريانة"]},
    # ---- Abroad: cities
    {"name": "Paris", "country": "FR", "kind": "city", "variants": ["paris", "pari", "باريس"]},
    {"name": "Lyon", "country": "FR", "kind": "city", "variants": ["lyon", "ليون"]},
    {"name": "Marseille", "country": "FR", "kind": "city", "variants": ["marseille", "marsilia", "marseil", "مرسيليا"]},
    {"name": "Nice", "country": "FR", "kind": "city", "variants": ["nice", "نيس"]},
    {"name": "Istanbul", "country": "TR", "kind": "city",
     "variants": ["istanbul", "istambul", "stamboul", "stambul", "إسطنبول", "اسطنبول"]},
    {"name": "Rome", "country": "IT", "kind": "city", "variants": ["rome", "roma", "روما"]},
    {"name": "Milan", "country": "IT", "kind": "city", "variants": ["milan", "milano", "ميلانو"]},
    {"name": "Madrid", "country": "ES", "kind": "city", "variants": ["madrid", "مدريد"]},
    {"name": "Barcelona", "country": "ES", "kind": "city", "variants": ["barcelone", "barcelona", "barca", "برشلونة"]},
    {"name": "London", "country": "GB", "kind": "city", "variants": ["londres", "london", "لندن"]},
    {"name": "Berlin", "country": "DE", "kind": "city", "variants": ["berlin", "برلين"]},
    {"name": "Geneva", "country": "CH", "kind": "city", "variants": ["geneve", "geneva", "جنيف"]},
    {"name": "Athens", "country": "GR", "kind": "city", "variants": ["athenes", "athens", "أثينا", "اثينا"]},
    {"name": "Dubai", "country": "AE", "kind": "city", "variants": ["dubai", "dubay", "دبي"]},
    {"name": "Doha", "country": "QA", "kind": "city", "variants": ["doha", "الدوحة"]},
    {"name": "Montreal", "country": "CA", "kind": "city", "variants": ["montreal", "monreal", "مونتريال"]},
    {"name": "Marrakesh", "country": "MA", "kind": "city", "variants": ["marrakech", "marrakesh", "marakech", "مراكش"]},
    {"name": "Casablanca", "country": "MA", "kind": "city", "variants": ["casablanca", "casa", "الدار البيضاء"]},
    {"name": "Cairo", "country": "EG", "kind": "city", "variants": ["le caire", "cairo", "el qahira", "القاهرة"]},
    {"name": "Tripoli", "country": "LY", "kind": "city", "variants": ["tripoli", "trablos", "طرابلس"]},
    {"name": "Algiers", "country": "DZ", "kind": "city", "variants": ["alger", "algiers", "الجزائر العاصمة"]},
    {"name": "Mecca", "country": "SA", "kind": "city", "coords": (21.42, 39.83),  # geocoder returns "Mecca East"
     "variants": ["la mecque", "mecca", "makka", "mekka", "مكة"]},
    {"name": "Tokyo", "country": "JP", "kind": "city", "variants": ["tokyo", "طوكيو"]},
    # ---- Abroad: countries (weather -> weather_city)
    {"name": "France", "country": "FR", "kind": "country", "weather_city": "Paris",
     "variants": ["france", "fransa", "franca", "فرنسا"]},
    {"name": "Turkey", "country": "TR", "kind": "country", "weather_city": "Istanbul",
     "variants": ["turquie", "turkey", "torkya", "turkia", "turkiya", "تركيا"]},
    {"name": "Morocco", "country": "MA", "kind": "country", "weather_city": "Marrakesh",
     "variants": ["maroc", "morocco", "el maghreb", "maghreb", "المغرب"]},
    {"name": "Italy", "country": "IT", "kind": "country", "weather_city": "Rome",
     "variants": ["italie", "italia", "italy", "طاليان", "إيطاليا", "ايطاليا"]},
    {"name": "Spain", "country": "ES", "kind": "country", "weather_city": "Madrid",
     "variants": ["espagne", "spain", "sbanya", "esbanya", "إسبانيا", "اسبانيا"]},
    {"name": "Germany", "country": "DE", "kind": "country", "weather_city": "Berlin",
     "variants": ["allemagne", "germany", "almania", "ألمانيا", "المانيا"]},
    {"name": "Canada", "country": "CA", "kind": "country", "weather_city": "Montreal", "variants": ["canada", "kanada", "كندا"]},
    {"name": "Greece", "country": "GR", "kind": "country", "weather_city": "Athens",
     "variants": ["grece", "greece", "el yunan", "اليونان"]},
    {"name": "Switzerland", "country": "CH", "kind": "country", "weather_city": "Geneva",
     "variants": ["suisse", "switzerland", "swisra", "سويسرا"]},
    {"name": "Egypt", "country": "EG", "kind": "country", "weather_city": "Cairo",
     "variants": ["egypte", "egypt", "masr", "مصر"]},
    {"name": "Libya", "country": "LY", "kind": "country", "weather_city": "Tripoli",
     "variants": ["libye", "libya", "lybia", "ليبيا"]},
    {"name": "Algeria", "country": "DZ", "kind": "country", "weather_city": "Algiers",
     "variants": ["algerie", "algeria", "dzayer", "el jazayer", "الجزائر"]},
    {"name": "United Arab Emirates", "country": "AE", "kind": "country", "weather_city": "Dubai",
     "variants": ["emirats", "uae", "el emarat", "الإمارات", "الامارات"]},
    {"name": "Mexico", "country": "MX", "kind": "country", "weather_city": "Mexico City",
     "variants": ["mexique", "mexico", "المكسيك"]},
    {"name": "Japan", "country": "JP", "kind": "country", "weather_city": "Tokyo",
     "variants": ["japon", "japan", "el yaban", "اليابان"]},
    {"name": "United Kingdom", "country": "GB", "kind": "country", "weather_city": "London",
     "variants": ["angleterre", "royaume uni", "uk", "england", "ingleterra", "بريطانيا", "إنجلترا"]},
    {"name": "United States", "country": "US", "kind": "country", "weather_city": "New York",
     "variants": ["etats unis", "usa", "amerika", "amerique", "أمريكا", "امريكا"]},
    {"name": "Saudi Arabia", "country": "SA", "kind": "country", "weather_city": "Jeddah",
     "variants": ["arabie saoudite", "saudi", "saudia", "el saoudia", "السعودية"]},
    {"name": "Qatar", "country": "QA", "kind": "country", "weather_city": "Doha", "variants": ["qatar", "9atar", "katar", "قطر"]},
    {"name": "Tunisia", "country": "TN", "kind": "country", "weather_city": "Tunis",
     "variants": ["tunisie", "tunisia", "tounes kol", "الجمهورية التونسية"]},
    # ---- Regions (no weather; the chatbot asks for a city)
    {"name": "Southern Tunisia", "country": "TN", "kind": "region",
     "variants": ["sud tunisien", "le sud", "jnoub", "el jnoub", "الجنوب التونسي", "الجنوب"]},
    {"name": "Europe", "country": "", "kind": "region", "variants": ["europe", "europa", "orouba", "أوروبا", "اوروبا"]},
]

# Words that must never be fuzzy-matched to a place (frequent query words close to a place name).
NO_FUZZY = {"hotel", "hotels", "taxi", "train", "change", "budget", "visa", "famma", "barcha", "louage",
            "chambre", "voyage", "nemchi", "nsafer", "passeport", "billet", "location", "karhba", "plage",
            "ghodwa", "tawa", "safra", "sfara", "programme", "transport", "prix", "dinar", "dinars", "euro",
            "mahleh", "behya", "metro", "medina", "musee", "maison"}
LATIN_PREFIXES = ("lel", "mel", "fel", "bel", "el", "l", "f", "b", "w", "m")
ARABIC_PREFIXES = ("بال", "وال", "فال", "لل", "ال", "ب", "ل", "و", "ف")
FUZZY_CUTOFF = 0.85


def normalize(text: str) -> str:
    """Lowercase, drop accents and Arabic diacritics, unify Arabic letter variants, remove punctuation."""
    t = unicodedata.normalize("NFKD", text.lower())
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub("[إأآا]", "ا", t).replace("ة", "ه").replace("ى", "ي").replace("ـ", "")
    t = re.sub(r"[^\w\s]", " ", t)          # punctuation -> space (digits kept: 9, 7, 3 in Arabizi)
    return re.sub(r"\s+", " ", t).strip()


_INDEX = {}
for _p in PLACES:
    for _v in _p["variants"] + [_p["name"]]:
        _INDEX.setdefault(normalize(_v), _p)
_FUZZY_KEYS = [k for k in _INDEX if len(k) >= 5]


def _strip_prefix(token: str) -> list[str]:
    prefixes = ARABIC_PREFIXES if re.match(r"[؀-ۿ]", token) else LATIN_PREFIXES
    return [token[len(p):] for p in prefixes if token.startswith(p) and len(token) - len(p) >= 3]


def _lookup(phrase: str, allow_fuzzy: bool):
    """Return (place, how) for a normalized phrase, or None."""
    if phrase in _INDEX:
        return _INDEX[phrase], "exact"
    first, _, rest = phrase.partition(" ")
    for stripped in _strip_prefix(first):
        candidate = f"{stripped} {rest}".strip()
        if candidate in _INDEX:
            return _INDEX[candidate], "prefix"
    if allow_fuzzy and len(phrase) >= 5 and phrase not in NO_FUZZY and not phrase.isdigit():
        close = difflib.get_close_matches(phrase, _FUZZY_KEYS, n=1, cutoff=FUZZY_CUTOFF)
        if close:
            return _INDEX[close[0]], "fuzzy"
    return None


def find_places(text: str) -> list[dict]:
    """All places mentioned in the text, in order of appearance."""
    tokens = normalize(text).split()
    used, found = [False] * len(tokens), []
    for n in (3, 2, 1):                                   # longest match first: "ain draham" before "ain"
        for i in range(len(tokens) - n + 1):
            if any(used[i:i + n]):
                continue
            phrase = " ".join(tokens[i:i + n])
            hit = _lookup(phrase, allow_fuzzy=n == 1)
            if hit:
                place, how = hit
                used[i:i + n] = [True] * n
                found.append({"pos": i, "surface": phrase, "name": place["name"], "country": place["country"],
                              "kind": place["kind"], "match": how,
                              "geocode_name": place.get("weather_city") or place.get("geocode_name") or place["name"],
                              "coords": place.get("coords"), "ambiguous": place.get("ambiguous", "")})
    return [{k: v for k, v in f.items() if k != "pos"} for f in sorted(found, key=lambda f: f["pos"])]


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--check"]:
        from src.apis import geocode, ApiError
        bad = 0
        for p in PLACES:
            if p["kind"] == "region":
                continue
            target = p.get("weather_city") or p.get("geocode_name") or p["name"]
            if p.get("coords"):
                print(f"ok    {p['name']:22} -> fixed coordinates {p['coords']}")
                continue
            try:
                g = geocode(target, country_code=p["country"])
                print(f"ok    {p['name']:22} -> {g['name']}, {g['country']} ({g['lat']:.2f}, {g['lon']:.2f})")
            except ApiError as e:
                bad += 1
                print(f"FAIL  {p['name']:22} -> {e}")
        print(f"\n{bad} place(s) not found by the geocoder")
    else:
        text = " ".join(sys.argv[1:]) or "nheb nemchi l touzer w ba3d l jandouba"
        print(text)
        for f in find_places(text):
            print(" ", f)
