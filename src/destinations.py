"""Destination knowledge base (data/destinations.json, built by scripts/build_destinations.py from Wikivoyage and
Open-Meteo, tags reviewed by hand): suggestions by preferences and season, activities and dishes of a place.

    from src.destinations import suggest, place_info
    suggest(tags=["beach", "relax"], trip_types=["honeymoon"], months={7})
    place_info("Djerba")   # activities, description, dishes (a city inherits its country's dishes)

Scoring of a destination for suggest() (transparent on purpose, every point is explained in "why"):
    +2 per wanted tag it has (beach, culture...)      +2 per wanted trip type it suits (honeymoon...)
    +2 x share of the wanted months that are good there (beach months if the user wants the beach and the
         place has beaches, sightseeing months otherwise)
Only places with a positive score are proposed; Tunisian and foreign destinations are listed separately, because
a Tunisian agency sells both (Tunisia: cities only; abroad: the best entry per country, city or country).
"""
import json
from functools import lru_cache
from pathlib import Path

KB_PATH = Path("data/destinations.json")
CREDIT = ("Destination information: Wikivoyage (CC BY-SA 4.0), Wikidata, Eurostat, "
          "(c) OpenStreetMap contributors (ODbL)")


@lru_cache(maxsize=1)
def _kb() -> dict:
    if not KB_PATH.exists():
        return {}
    data = json.loads(KB_PATH.read_text(encoding="utf-8"))
    return {p["name"]: p for p in data["places"]}


def available() -> bool:
    return bool(_kb())


def _country_entry(code: str) -> dict | None:
    return next((p for p in _kb().values() if p["kind"] == "country" and p["country"] == code), None)


def dishes_of(entry: dict) -> tuple[list[str], str | None]:
    """Own dishes, or the country's for a city. Returns (dishes, name of the entry they come from)."""
    if entry.get("dishes"):
        return entry["dishes"], entry["name"]
    c = _country_entry(entry["country"])
    return (c["dishes"], c["name"]) if c and c.get("dishes") else ([], None)


def _enrich(entry: dict) -> dict:
    """Enrichment of the entry (scripts/enrich_destinations.py), with the country-level data (Eurostat prices and
    seasonality, Wikidata facts) inherited by a city from its country."""
    own = entry.get("enrich") or {}
    c = _country_entry(entry["country"]) if entry["kind"] == "city" else None
    ce = (c or {}).get("enrich") or {}
    return {**{k: ce[k] for k in ("prices", "season", "country_facts") if k in ce}, **own}


def _price_note(pli: float) -> str:
    return (f"prices about {round(100 - pli)} % below the EU average" if pli < 95 else
            f"prices about {round(pli - 100)} % above the EU average" if pli > 105 else "prices close to the EU average")


def place_info(name: str) -> dict | None:
    e = _kb().get(name)
    if not e:
        return None
    dishes, from_ = dishes_of(e)
    info = {"place": e["name"], "description": e.get("description", ""), "activities": e.get("activities", [])[:8],
            "dishes": dishes[:8], "source": e.get("source")}
    if from_ and from_ != e["name"]:
        info["dishes_of"] = from_                       # e.g. dishes of Tunisia for Djerba
    if e.get("climate", {}).get("sightseeing_months"):
        info["pleasant_months"] = e["climate"]["sightseeing_months"]
    en = _enrich(e)
    unesco = en.get("unesco_sites_nearby") or en.get("unesco_sites")
    if unesco:
        info["unesco_world_heritage"] = unesco[:6]
    if not info["activities"] and en.get("osm", {}).get("attractions"):
        info["activities"] = en["osm"]["attractions"][:8]          # OpenStreetMap when Wikivoyage has none
    if en.get("country_facts"):
        f = en["country_facts"]
        info["country_facts"] = {k: v for k, v in (("capital", f.get("capital")), ("currency", f.get("currencies")),
                                                   ("languages", f.get("official_languages"))) if v}
    if en.get("prices"):
        info["price_level"] = f"{_price_note(en['prices']['pli'])} (Eurostat {en['prices'].get('year', '')})"
    if en.get("season"):
        info["busy_months"], info["quiet_months"] = en["season"]["busy_months"], en["season"]["quiet_months"]
    return info


# countries of the knowledge base inside a region the user can name ("f europe")
REGION_COUNTRIES = {"Europe": {"FR", "IT", "ES", "GB", "DE", "CH", "GR", "TR"}}


def suggest(tags=(), trip_types=(), months=(), k_each: int = 3, region: str | None = None) -> dict | None:
    """Best destinations in Tunisia and abroad for the preferences. None if the base is missing or nothing
    matches (the caller then falls back to the agency catalogue). region: keep only that region's countries."""
    kb = _kb()
    if not kb or not (tags or trip_types or months):
        return None
    only = REGION_COUNTRIES.get(region) if region else None
    tags, trip_types, months = set(tags), set(trip_types), set(months)
    scored = []
    for e in kb.values():
        if e["kind"] not in ("city", "country"):
            continue
        if only is not None and e["country"] not in only:
            continue
        why, score = [], 0.0
        for t in sorted(tags & set(e.get("tags", []))):
            score += 2
            why.append(t)
        for t in sorted(trip_types & set(e.get("trip_types", []))):
            score += 2
            why.append(t)
        clim = e.get("climate") or {}
        if months and clim:
            beachy = "beach" in tags and "beach" in e.get("tags", [])
            good = set(clim.get("beach_months" if beachy else "sightseeing_months", []))
            fit = len(months & good) / len(months)
            score += 2 * fit
            if fit:
                why.append(f"{'beach' if beachy else 'pleasant'} weather in {round(100 * fit)} % of those months")
        en = _enrich(e)
        if "budget" in trip_types and en.get("prices"):           # objective price level (Eurostat)
            pli = en["prices"]["pli"]
            if pli < 95 or pli > 105:
                score += 1 if pli < 95 else -1
                why.append(_price_note(pli))
        if months and en.get("season"):
            busy, quiet = set(en["season"]["busy_months"]), set(en["season"]["quiet_months"])
            if months <= busy:
                why.append("high season (crowded)")
            elif months <= quiet:
                why.append("quiet season")
                if "relax" in tags:
                    score += 0.5
        if tags or trip_types:                          # preferences given: the place must match at least one
            if not (tags & set(e.get("tags", [])) or trip_types & set(e.get("trip_types", []))):
                continue
        if score > 0:
            scored.append((score, e, why))
    if not scored:
        return None
    scored.sort(key=lambda x: (-x[0], x[1]["kind"] != "city", x[1]["name"]))   # cities before countries on ties

    def pick(home: bool):
        out, countries = [], set()
        for s, e, why in scored:
            if (e["country"] == "TN") != home or len(out) >= k_each:
                continue
            if home and e["kind"] == "country":         # "Tunisia" is not a suggestion for a Tunisian agency
                continue
            if not home and e["country"] in countries:  # abroad: one entry per country (Turkey OR Istanbul)
                continue
            countries.add(e["country"])
            out.append({"place": e["name"], "country": e["country"], "why": why,
                        "description": e.get("description", "")[:200], "source": e.get("source")})
        return out
    return {"in_tunisia": pick(True), "abroad": pick(False)}
