"""Build the destination knowledge base data/destinations.json from open sources (no LLM-written facts).

For every place module 4 knows (src/places.py: cities and countries, regions skipped):
    Wikivoyage (English, CC BY-SA 4.0)  description (lead), activities ("See"/"Do" listings or sub-headings),
                                        dishes (terms in italics in the "Eat" section), keyword counts -> tags
    Open-Meteo archive (CC BY 4.0)      monthly climate of the last full year -> good months for the beach and
                                        for sightseeing (computed, see BEACH / SIGHTSEEING below)
Tags (beach, mountains, desert, culture, nature, relax, nightlife, shopping) and trip types (honeymoon, family,
budget, adventure) are first guessed from keyword counts in the Wikivoyage text (weak labels), then REVIEWED by a
human in data/destinations_review.csv: the *_final columns, when filled, override the guesses at the next run.

Usage (from the project root; pages are cached in data/raw/wikivoyage/, so reruns are fast and offline):
    python scripts/build_destinations.py                 # fetch + build + write the review sheet
    python scripts/build_destinations.py --only Djerba Tozeur
    (edit data/destinations_review.csv, then run again to apply the review)
Licence: texts from Wikivoyage are CC BY-SA 4.0 - the interface credits "Wikivoyage" and links every source page.
"""
import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import apis  # noqa: E402
from src.places import PLACES  # noqa: E402

API = "https://en.wikivoyage.org/w/api.php"
UA = "travel-chatbot-student-project/1.0 (https://github.com/Ryan1999999999/Travel-Chatbot; university NLP project)"
CACHE = Path("data/raw/wikivoyage")
OUT = Path("data/destinations.json")
REVIEW = Path("data/destinations_review.csv")
TITLE_OVERRIDES = {"Djerba": "Djerba", "Sidi Bou Saïd": "Sidi Bou Said",
                   "Kélibia": "Kelibia", "Gabès": "Gabes", "Kébili": "Kebili", "Béja": "Beja", "Médenine": "Medenine",
                   "Le Kef": "El Kef", "Marrakesh": "Marrakech", "Mecca": "Mecca", "Montreal": "Montreal"}

# Pages found by the API that are NOT the place (checked during the review): Béja -> Beja in Portugal,
# Médenine -> redirect to the "Central Coastal Tunisia" region page. No Wikivoyage data for them.
WRONG_PAGES = {"Béja", "Médenine"}

TAG_WORDS = {   # counted in the lowercased page text (whole words), per 10,000 characters
    "beach": ["beach", "beaches", "swimming", "seaside", "snorkelling", "snorkeling", "diving"],
    "mountains": ["mountain", "mountains", "hiking", "trekking", "ski", "skiing", "peak"],
    "desert": ["desert", "dunes", "sahara", "oasis", "oases", "camel"],
    "culture": ["museum", "unesco", "medina", "historic", "ruins", "roman", "mosque", "cathedral", "palace",
                "monument", "archaeological"],
    "nature": ["forest", "national park", "lake", "waterfall", "wildlife", "birds", "gorge"],
    "relax": ["spa", "quiet", "relax", "relaxing", "peaceful", "calm", "thalasso", "thalassotherapy", "resort"],
    "nightlife": ["nightlife", "nightclub", "nightclubs", "club", "bars", "disco"],
    "shopping": ["shopping", "souk", "souks", "market", "bazaar", "mall", "handicrafts"],
}
TRIP_WORDS = {
    "honeymoon": ["romantic", "honeymoon", "couples", "luxury"],
    "family": ["family", "families", "children", "kids", "water park", "zoo", "aquarium"],
    "budget": ["cheap", "budget", "inexpensive", "affordable"],
    "adventure": ["hiking", "trekking", "adventure", "diving", "quad", "camel", "climbing"],
}
TAG_THRESHOLD, TRIP_THRESHOLD = 1.5, 1.0        # occurrences per 10,000 characters to propose the tag
BEACH = dict(min_max_c=27.0, max_rain_mm=30.0)                    # good beach month
# pleasant for walking around; 120 mm (not 70) because rainy-climate cities (Tokyo, Milan, Rome in a wet year)
# had almost no "pleasant" month with 70 mm
SIGHTSEEING = dict(min_max_c=15.0, max_max_c=31.0, max_rain_mm=120.0)


# ---------------------------------------------------------------- fetch (cached)
def fetch(title: str) -> dict | None:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (re.sub(r"[^\w\-]+", "_", title) + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    params = {"action": "parse", "page": title, "prop": "wikitext", "redirects": 1, "format": "json",
              "formatversion": 2}
    req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(params)}", headers={"User-Agent": UA})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                data = json.loads(r.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 4:           # rate limited: wait (server's Retry-After if given)
                wait = int(e.headers.get("Retry-After") or 0) or 15 * (attempt + 1)
                print(f"  {title}: rate limited, waiting {wait} s")
                time.sleep(wait)
                continue
            print(f"  {title}: request failed ({e})")
            return None
        except Exception as e:
            print(f"  {title}: request failed ({e})")
            return None
    time.sleep(2)                                    # be polite with Wikimedia servers
    if "parse" not in data:
        print(f"  {title}: no Wikivoyage page ({data.get('error', {}).get('code', '?')})")
        data = {"missing": True}
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


# ---------------------------------------------------------------- wikitext helpers
def templates(text: str):
    """Top-level {{...}} templates with their (start, end) span; handles nested templates."""
    out, depth, start, i = [], 0, None, 0
    while i < len(text) - 1:
        two = text[i:i + 2]
        if two == "{{":
            if depth == 0:
                start = i
            depth += 1
            i += 2
            continue
        if two == "}}" and depth:
            depth -= 1
            i += 2
            if depth == 0:
                out.append((text[start + 2:i - 2], start, i))
            continue
        i += 1
    return out


def params(body: str) -> tuple[str, dict]:
    """'see | name=Ribat | url=...' -> ('see', {'name': 'Ribat', ...}); splits on | outside nested braces/links."""
    parts, depth, cur = [], 0, ""
    for ch_i, ch in enumerate(body):
        if body[ch_i:ch_i + 2] in ("{{", "[[") :
            depth += 1
        if body[ch_i:ch_i + 2] in ("}}", "]]") and depth:
            depth -= 1
        if ch == "|" and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    name = parts[0].strip().lower()
    kv = {}
    for p in parts[1:]:
        if "=" in p:
            k, v = p.split("=", 1)
            kv[k.strip().lower()] = v.strip()
    return name, kv


def plain(text: str) -> str:
    """Wikitext -> plain text (links, templates, refs, formatting removed)."""
    t = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^>]*/>|<!--.*?-->", "", text, flags=re.S)
    for body, s, e in reversed(templates(t)):
        t = t[:s] + t[e:]
    t = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", t)          # [[a|b]] -> b
    t = re.sub(r"\[https?://\S+ ([^\]]*)\]", r"\1", t)
    t = re.sub(r"'{2,}", "", t)
    t = re.sub(r"<[^>]+>", "", t)
    return re.sub(r"[ \t]+", " ", t).strip()


def sections(wikitext: str) -> dict:
    """Level-2 sections: {'see': text, 'do': text, 'eat': text, ...} + '_lead'."""
    parts = re.split(r"^==\s*([^=].*?)\s*==\s*$", wikitext, flags=re.M)
    out = {"_lead": parts[0]}
    for i in range(1, len(parts) - 1, 2):
        out[parts[i].strip().lower()] = parts[i + 1]
    return out


def listings(text: str, kinds=("see", "do")) -> list[str]:
    names = []
    for body, _, _ in templates(text):
        name, kv = params(body)
        kind = kv.get("type", "").lower() if name in ("listing", "marker") else name
        if kind in kinds and kv.get("name"):
            n = plain(kv["name"])
            if n and n not in names:
                names.append(n)
    return names


def subheadings(text: str) -> list[str]:
    return [h.strip() for h in re.findall(r"^===\s*([^=].*?)\s*===\s*$", text, flags=re.M)]


def italics(text: str) -> list[str]:
    """Terms in ''italics'' (not bold), 1-4 words: Wikivoyage writes local dish names that way."""
    t = re.sub(r"'''+[^']*'''+", " ", text)
    out = []
    for term in re.findall(r"(?<!')''([^'\n]{2,40})''(?!')", t):
        term = plain(term).strip(" ,.;:")
        if term and 1 <= len(term.split()) <= 4 and term.lower() not in (o.lower() for o in out):
            out.append(term)
    return out


def lead_text(lead: str, max_chars=320) -> str:
    t = plain(lead)
    t = " ".join(line for line in t.splitlines() if line and not line.startswith(("*", "#", "|", "!", "{", "[[File")))
    sentences = re.split(r"(?<=[.!?])\s+", t)
    out = ""
    for s in sentences:
        if len(out) + len(s) > max_chars:
            break
        out += (" " if out else "") + s
    return out or t[:max_chars]


def scores(text: str, table: dict) -> dict:
    low = plain(text).lower()
    per = 10000 / max(len(low), 1)
    return {k: round(sum(len(re.findall(rf"(?<!\w){re.escape(w)}(?!\w)", low)) for w in ws) * per, 2)
            for k, ws in table.items()}


# ---------------------------------------------------------------- climate
def good_months(place: dict) -> dict:
    target = place.get("weather_city") or place.get("geocode_name") or place["name"]
    try:
        c = apis.get_climate(target, country_code=place["country"], coords=place.get("coords"))
    except apis.ApiError as e:
        print(f"  {place['name']}: no climate ({e})")
        return {}
    months = c["months"]
    beach = [m["month"] for m in months if m["avg_max_c"] is not None and m["avg_max_c"] >= BEACH["min_max_c"]
             and (m["rain_mm"] or 0) <= BEACH["max_rain_mm"]]
    sights = [m["month"] for m in months if m["avg_max_c"] is not None
              and SIGHTSEEING["min_max_c"] <= m["avg_max_c"] <= SIGHTSEEING["max_max_c"]
              and (m["rain_mm"] or 0) <= SIGHTSEEING["max_rain_mm"]]
    return {"reference_year": c["reference_year"], "measured_in": target, "beach_months": beach,
            "sightseeing_months": sights,
            "monthly": [{"month": m["month"], "min_c": m["avg_min_c"], "max_c": m["avg_max_c"],
                         "rain_mm": m["rain_mm"]} for m in months]}


# ---------------------------------------------------------------- build
def build_entry(place: dict) -> dict:
    title = TITLE_OVERRIDES.get(place["name"], place["name"])
    page = None if place["name"] in WRONG_PAGES else fetch(title)
    entry = {"name": place["name"], "country": place["country"], "kind": place["kind"]}
    if page and not page.get("missing"):
        wt = page["parse"]["wikitext"]
        real_title = page["parse"]["title"]
        sec = sections(wt)
        see_do = sec.get("see", "") + sec.get("do", "")
        acts = listings(see_do) or [h for h in subheadings(see_do) if len(h) < 40]
        entry.update({
            "source": f"https://en.wikivoyage.org/wiki/{urllib.parse.quote(real_title.replace(' ', '_'))}",
            "licence": "CC BY-SA 4.0 (Wikivoyage)",
            "description": lead_text(sec["_lead"]),
            "activities_auto": acts[:10],
            # dishes only from country pages: in city pages the italic words of "Eat" are restaurant vocabulary
            # ("cartes", "menus"...); a city inherits its country's dishes in the chatbot
            "dishes_auto": italics(sec.get("eat", ""))[:12] if place["kind"] == "country" else [],
            "tag_scores": scores(wt, TAG_WORDS), "trip_scores": scores(wt, TRIP_WORDS),
        })
    else:
        entry.update({"source": None, "description": "", "activities_auto": [], "dishes_auto": [],
                      "tag_scores": {}, "trip_scores": {}})
    entry["tags_auto"] = [k for k, v in entry["tag_scores"].items() if v >= TAG_THRESHOLD]
    entry["trip_types_auto"] = [k for k, v in entry["trip_scores"].items() if v >= TRIP_THRESHOLD]
    entry["climate"] = good_months(place)
    return entry


def apply_review(entries: list[dict]) -> None:
    """*_final columns of the review sheet override the automatic guesses; '-' means 'empty on purpose'."""
    if not REVIEW.exists():
        return
    rev = pd.read_csv(REVIEW, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("name")
    for e in entries:
        if e["name"] not in rev.index:
            continue
        r = rev.loc[e["name"]]
        for field in ("tags", "trip_types", "dishes", "activities"):
            col = f"{field}_final"
            if col in r and r[col].strip():
                e[field] = [] if r[col].strip() == "-" else [x.strip() for x in r[col].split(";") if x.strip()]
                e[f"{field}_reviewed"] = True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", help="build only these place names")
    args = ap.parse_args()
    places = [p for p in PLACES if p["kind"] in ("city", "country") and (not args.only or p["name"] in args.only)]
    entries = []
    for i, p in enumerate(places, 1):
        print(f"[{i}/{len(places)}] {p['name']}")
        entries.append(build_entry(p))
    for e in entries:                                  # defaults = automatic guesses, then the human review
        e["tags"], e["trip_types"] = e["tags_auto"], e["trip_types_auto"]
        e["dishes"], e["activities"] = e["dishes_auto"], e["activities_auto"]
    apply_review(entries)

    if args.only and OUT.exists():                     # partial run: update those entries only
        old = {e["name"]: e for e in json.loads(OUT.read_text(encoding="utf-8"))["places"]}
        old.update({e["name"]: e for e in entries})
        entries = list(old.values())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"sources": ["Wikivoyage (CC BY-SA 4.0)", "Open-Meteo.com (CC BY 4.0)"],
                               "places": entries}, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = []
    old_rev = (pd.read_csv(REVIEW, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("name")
               if REVIEW.exists() else None)
    for e in entries:
        keep = lambda col: old_rev.loc[e["name"], col] if old_rev is not None and e["name"] in old_rev.index \
            and col in old_rev.columns else ""
        rows.append({"name": e["name"], "country": e["country"], "kind": e["kind"], "source": e.get("source") or "",
                     "tags_auto": ";".join(e["tags_auto"]), "tags_final": keep("tags_final"),
                     "trip_types_auto": ";".join(e["trip_types_auto"]), "trip_types_final": keep("trip_types_final"),
                     "dishes_auto": ";".join(e["dishes_auto"]), "dishes_final": keep("dishes_final"),
                     "activities_auto": ";".join(e["activities_auto"][:6]),
                     "activities_final": keep("activities_final"),
                     "beach_months": ",".join(map(str, e["climate"].get("beach_months", []))),
                     "sightseeing_months": ",".join(map(str, e["climate"].get("sightseeing_months", [])))})
    pd.DataFrame(rows).to_csv(REVIEW, index=False, encoding="utf-8-sig")
    n_src = sum(1 for e in entries if e.get("source"))
    print(f"\n{len(entries)} places, {n_src} with a Wikivoyage page -> {OUT}")
    print(f"review sheet -> {REVIEW} (fill the *_final columns, ';' between items, '-' = none, then rerun)")
    no_dish = [e["name"] for e in entries if e["kind"] == "country" and not e["dishes"]]
    if no_dish:
        print(f"countries without dishes found (fill dishes_final): {', '.join(no_dish)}")


if __name__ == "__main__":
    main()
