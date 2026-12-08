"""Enrich data/destinations.json with three more open sources (no key, no account). Run AFTER build_destinations.py.

    Eurostat (open data, reuse with attribution)   for European countries (not Tunisia / Morocco / Gulf):
        tec00120   price level index of household consumption (EU27 = 100)  -> objective "cheaper / dearer"
        tour_occ_nim  monthly nights spent in tourist accommodation        -> busy and quiet months
    Wikidata (CC0)                                 every country: capital, currency, official languages, and the
                                                   UNESCO World Heritage sites (with coordinates -> sites near
                                                   each city of the base)
    OpenStreetMap via the Overpass API (ODbL, (c) OpenStreetMap contributors)   every city: number of beaches,
                                                   museums, historic sites, peaks, nature reserves, bars, malls and
                                                   markets within 20 km + well-known attractions (with a Wikidata id)

OSM counts also give a SECOND automatic tagger (beach if >= 3 beaches...), with thresholds fixed below BEFORE
looking at the reviewed tags; its precision / recall against the reviewed tags is written to
reports/enrich_summary.txt, next to the Wikivoyage keyword tagger.

    python scripts/enrich_destinations.py               (all sources; ~10-15 min the first time, then cached)
    python scripts/enrich_destinations.py --skip-osm    (Eurostat + Wikidata only, ~1 min)
Raw answers are cached in data/raw/enrich/ (not in Git). Rerun after every build_destinations.py.
"""
import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import apis  # noqa: E402
from src.places import PLACES  # noqa: E402

KB = Path("data/destinations.json")
CACHE = Path("data/raw/enrich")
UA = "travel-chatbot-student-project/1.0 (https://github.com/Ryan1999999999/Travel-Chatbot; university NLP project)"
EUROSTAT = "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
SPARQL = "https://query.wikidata.org/sparql"
OVERPASS = "https://overpass-api.de/api/interpreter"
EUROSTAT_GEO = {"GR": "EL", "GB": "UK"}          # ISO 3166 -> Eurostat country codes
RADIUS_M = 20000
# OSM tagger: thresholds chosen a priori (not tuned on the reviewed tags)
OSM_TAG_RULES = {"beach": ("beaches", 3), "mountains": ("peaks", 10), "culture": ("museums", 5),
                 "nature": ("nature_reserves", 2), "nightlife": ("bars", 100), "shopping": ("malls_markets", 5)}
OSM_TAG_EXTRA = {"culture": ("historic", 15)}    # culture also if >= 15 historic sites


# ---------------------------------------------------------------- HTTP with cache and polite retries
def http_json(url: str, data: str | None = None, tries: int = 4, pause: float = 1.0):
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1((url + (data or "")).encode("utf-8")).hexdigest()[:20]
    path = CACHE / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    body = data.encode("utf-8") if data is not None else None
    for attempt in range(tries):
        req = urllib.request.Request(url, data=body, headers={"User-Agent": UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                out = json.loads(r.read().decode("utf-8"))
            path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            time.sleep(pause)
            return out
        except urllib.error.HTTPError as e:
            if e.code in (429, 502, 503, 504) and attempt < tries - 1:
                wait = int(e.headers.get("Retry-After") or 0) or 20 * (attempt + 1)
                print(f"    server busy (HTTP {e.code}), waiting {wait} s")
                time.sleep(wait)
                continue
            print(f"    HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}")
            return None
        except Exception as e:
            if attempt < tries - 1:
                time.sleep(10)
                continue
            print(f"    request failed: {e}")
            return None
    return None


# ---------------------------------------------------------------- Eurostat (JSON-stat 2.0)
def jsonstat_rows(js: dict):
    """Flatten a JSON-stat 2.0 dataset: yields ({dimension: code}, value)."""
    ids, sizes = js["id"], js["size"]
    codes = []
    for d in ids:
        index = js["dimension"][d]["category"]["index"]
        if isinstance(index, list):
            codes.append(index)
        else:
            codes.append([c for c, _ in sorted(index.items(), key=lambda kv: kv[1])])
    values = js["value"]
    items = values.items() if isinstance(values, dict) else enumerate(values)
    for flat, v in items:
        if v is None:
            continue
        flat, coord = int(flat), {}
        for d, size, cs in zip(reversed(ids), reversed(sizes), reversed(codes)):
            coord[d] = cs[flat % size]
            flat //= size
        yield coord, v


def eurostat(dataset: str, **filters):
    q = [("format", "JSON"), ("lang", "en")]
    for k, v in filters.items():
        for x in (v if isinstance(v, list) else [v]):
            q.append((k, str(x)))
    return http_json(EUROSTAT + dataset + "?" + urllib.parse.urlencode(q))


def price_levels(countries: list[str]) -> dict:
    """{ISO code: {"pli": value, "year": y}} from tec00120 (price level index, EU27 = 100)."""
    geo = [EUROSTAT_GEO.get(c, c) for c in countries]
    js = eurostat("tec00120", geo=geo, lastTimePeriod=1)
    out = {}
    if not js:
        return out
    back = {EUROSTAT_GEO.get(c, c): c for c in countries}
    for coord, v in jsonstat_rows(js):
        na = coord.get("na_item", "PLI")
        if "PLI" in na and coord.get("geo") in back:
            out[back[coord["geo"]]] = {"pli": round(float(v), 1), "year": coord.get("time")}
    return out


def month_of(time_code: str) -> int | None:
    m = re.search(r"\d{4}[-M]?(\d{2})$", time_code)
    return int(m.group(1)) if m else None


def seasonality_from_rows(rows) -> dict | None:
    """rows: iterable of (time code, nights). Average per calendar month over the years present."""
    per_month = {}
    for t, v in rows:
        m = month_of(t)
        if m:
            per_month.setdefault(m, []).append(float(v))
    if len(per_month) < 12:
        return None
    avg = {m: sum(v) / len(v) for m, v in per_month.items()}
    total = sum(avg.values())
    share = {m: avg[m] / total for m in range(1, 13)}
    return {"monthly_share_pct": [round(100 * share[m], 1) for m in range(1, 13)],
            "busy_months": [m for m in range(1, 13) if share[m] >= 1.2 / 12],
            "quiet_months": [m for m in range(1, 13) if share[m] <= 0.8 / 12],
            "peak_month": max(share, key=share.get)}


def seasonality(country: str) -> dict | None:
    geo = EUROSTAT_GEO.get(country, country)
    js = eurostat("tour_occ_nim", geo=geo, unit="NR", c_resid="TOTAL", nace_r2="I551-I553", lastTimePeriod=36)
    if not js:                                    # filter combination refused: take everything and filter here
        js = eurostat("tour_occ_nim", geo=geo, lastTimePeriod=36)
    if not js:
        return None
    rows = [(c["time"], v) for c, v in jsonstat_rows(js)
            if c.get("unit", "NR") == "NR" and c.get("c_resid", "TOTAL") == "TOTAL"
            and c.get("nace_r2", "I551-I553") == "I551-I553"]
    s = seasonality_from_rows(rows)
    if s:
        s["years"] = sorted({c[:4] for c, _ in rows})
    return s


# ---------------------------------------------------------------- Wikidata
def sparql(query: str):
    return http_json(SPARQL + "?" + urllib.parse.urlencode({"query": query, "format": "json"}), pause=1.0)


def country_facts(countries: list[str]) -> dict:
    values = " ".join(f'"{c}"' for c in countries)
    js = sparql(f"""SELECT ?code (SAMPLE(?capL) AS ?capital) (GROUP_CONCAT(DISTINCT ?cur; separator=",") AS ?currencies)
       (GROUP_CONCAT(DISTINCT ?langL; separator=", ") AS ?languages) WHERE {{
      VALUES ?code {{ {values} }}
      ?c wdt:P297 ?code .
      OPTIONAL {{ ?c wdt:P36 ?cap . ?cap rdfs:label ?capL . FILTER(LANG(?capL) = "en") }}
      OPTIONAL {{ ?c wdt:P38 ?curItem . ?curItem wdt:P498 ?cur . }}
      OPTIONAL {{ ?c wdt:P37 ?lang . ?lang rdfs:label ?langL . FILTER(LANG(?langL) = "en") }}
    }} GROUP BY ?code""")
    out = {}
    for b in (js or {}).get("results", {}).get("bindings", []):
        g = lambda k: b.get(k, {}).get("value", "")
        out[g("code")] = {"capital": g("capital"), "currencies": [c for c in g("currencies").split(",") if c],
                          "official_languages": [l for l in g("languages").split(", ") if l]}
    return out


def unesco_sites(countries: list[str]) -> dict:
    """One query per country (a single query for all countries times out on the public Wikidata endpoint)."""
    out = {}
    for code in countries:
        js = sparql(f"""SELECT ?site ?siteLabel ?coord ?links WHERE {{
          ?c wdt:P297 "{code}" .
          ?site wdt:P1435 wd:Q9259 ; wdt:P17 ?c ; wikibase:sitelinks ?links .
          OPTIONAL {{ ?site wdt:P625 ?coord }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
        }} ORDER BY DESC(?links) LIMIT 60""")
        sites = {}
        for b in (js or {}).get("results", {}).get("bindings", []):
            coord = re.findall(r"-?\d+(?:\.\d+)?", b.get("coord", {}).get("value", ""))
            name = b["siteLabel"]["value"]
            if re.fullmatch(r"Q\d+", name) or name in sites:     # no English label / several coordinates
                continue
            sites[name] = {"name": name, "links": int(b["links"]["value"]),
                           "lon": float(coord[0]) if coord else None, "lat": float(coord[1]) if coord else None}
        if sites:
            out[code] = sorted(sites.values(), key=lambda x: -x["links"])
    return out


def km(lat1, lon1, lat2, lon2) -> float:
    from math import asin, cos, radians, sin, sqrt
    a = sin(radians(lat2 - lat1) / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371 * asin(sqrt(a))


# ---------------------------------------------------------------- OpenStreetMap (Overpass)
OSM_COUNTS = [
    ("beaches", '["natural"="beach"]'),
    ("museums", '["tourism"="museum"]'),
    ("historic", '["historic"~"^(castle|monument|archaeological_site|fort|ruins|city_gate)$"]'),
    ("peaks", '["natural"="peak"]'),
    ("nature_reserves", '["leisure"="nature_reserve"]'),
    ("bars", '["amenity"~"^(bar|pub|nightclub)$"]'),
    ("malls_markets", '["shop"="mall"]'),
    ("_markets", '["amenity"="marketplace"]'),
]


def osm_city(lat: float, lon: float) -> dict | None:
    around = f"(around:{RADIUS_M},{lat},{lon})"
    q = "[out:json][timeout:120];\n" + "".join(f"nwr{around}{sel};out count;\n" for _, sel in OSM_COUNTS)
    q += f'nwr{around}["tourism"="attraction"]["name"]["wikidata"];out tags 40;\n'
    js = http_json(OVERPASS, data="data=" + urllib.parse.quote(q), pause=4.0)
    if not js:
        return None
    counts = [int(e["tags"].get("total", 0)) for e in js.get("elements", []) if e.get("type") == "count"]
    if len(counts) != len(OSM_COUNTS):
        return None
    c = {name: n for (name, _), n in zip(OSM_COUNTS, counts)}
    c["malls_markets"] += c.pop("_markets")
    attractions = []
    for e in js.get("elements", []):
        if e.get("type") != "count":
            t = e.get("tags", {})
            name = t.get("name:en") or t.get("name")
            if name and name not in attractions:
                attractions.append(name)
    return {"radius_km": RADIUS_M // 1000, "counts": c, "attractions": attractions[:12]}


def osm_tags(counts: dict) -> list[str]:
    tags = [t for t, (k, n) in OSM_TAG_RULES.items() if counts.get(k, 0) >= n]
    for t, (k, n) in OSM_TAG_EXTRA.items():
        if t not in tags and counts.get(k, 0) >= n:
            tags.append(t)
    return tags


# ---------------------------------------------------------------- main
def pr(pairs) -> tuple[float, float]:
    tp = fp = fn = 0
    for auto, gold in pairs:
        tp, fp, fn = tp + len(auto & gold), fp + len(auto - gold), fn + len(gold - auto)
    return (tp / (tp + fp) if tp + fp else float("nan"), tp / (tp + fn) if tp + fn else float("nan"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-osm", action="store_true")
    args = ap.parse_args()
    if not KB.exists():
        sys.exit("data/destinations.json missing: run scripts/build_destinations.py first")
    kb = json.loads(KB.read_text(encoding="utf-8"))
    entries = kb["places"]
    countries = sorted({e["country"] for e in entries})
    by_name = {p["name"]: p for p in PLACES}

    print("Wikidata: country facts and UNESCO World Heritage sites...")
    facts, unesco = country_facts(countries), unesco_sites(countries)
    print(f"  facts for {len(facts)} countries, UNESCO sites for {len(unesco)} countries")
    print("Eurostat: price levels and seasonality...")
    prices = price_levels(countries)
    season = {}
    for c in countries:
        if c in ("TN", "MA", "DZ", "LY", "EG", "AE", "QA", "SA", "JP", "US", "MX", "CA"):
            continue                                  # not covered by Eurostat tourism statistics
        s = seasonality(c)
        if s:
            season[c] = s
    print(f"  price levels for {sorted(prices)} | seasonality for {sorted(season)}")

    osm_done = 0
    for e in entries:
        en = {}
        c = e["country"]
        if e["kind"] == "country":
            if c in facts:
                en["country_facts"] = facts[c]
            if unesco.get(c):
                en["unesco_sites"] = [s["name"] for s in unesco[c][:12]]
        if c in prices:
            en["prices"] = {**prices[c], "source": "Eurostat tec00120 (EU27 = 100)"}
        if c in season:
            en["season"] = {**season[c], "source": "Eurostat tour_occ_nim (nights spent, country level)"}
        if e["kind"] == "city":
            p = by_name.get(e["name"], {})
            try:
                loc = apis._locate(p.get("geocode_name") or e["name"], "en", c, p.get("coords"))
            except apis.ApiError as err:
                loc = None
                print(f"  {e['name']}: no coordinates ({err})")
            if loc:
                near = [s for s in unesco.get(c, []) if s["lat"] is not None
                        and km(loc["lat"], loc["lon"], s["lat"], s["lon"]) <= 40]
                if near:
                    en["unesco_sites_nearby"] = [s["name"] for s in near[:6]]
                if not args.skip_osm:
                    print(f"  OSM {e['name']}...")
                    o = osm_city(loc["lat"], loc["lon"])
                    if o:
                        en["osm"] = {**o, "tags": osm_tags(o["counts"])}
                        osm_done += 1
        e["enrich"] = en
    kb["sources"] = sorted(set(kb.get("sources", [])) | {
        "Eurostat (tec00120, tour_occ_nim)", "Wikidata (CC0)", "(c) OpenStreetMap contributors (ODbL), via Overpass"})
    KB.write_text(json.dumps(kb, ensure_ascii=False, indent=1), encoding="utf-8")

    # second automatic tagger (OSM) vs the reviewed tags, on cities with OSM counts; Wikivoyage tagger alongside
    tagset = set(OSM_TAG_RULES)
    cities = [e for e in entries if e["kind"] == "city" and e["enrich"].get("osm")]
    osm_pr = pr((set(e["enrich"]["osm"]["tags"]), set(e.get("tags", [])) & tagset) for e in cities)
    wv_pr = pr((set(e.get("tags_auto", [])) & tagset, set(e.get("tags", [])) & tagset) for e in cities)
    lines = [f"Enrichment: {len(facts)} countries with Wikidata facts, {sum(1 for v in unesco.values() if v)} with "
             f"UNESCO sites, {len(prices)} with Eurostat prices, {len(season)} with Eurostat seasonality, "
             f"{osm_done} cities with OpenStreetMap counts",
             "", f"automatic tags vs reviewed tags ({len(cities)} cities, tags {sorted(tagset)}):",
             f"  OpenStreetMap counts (thresholds fixed a priori): precision {osm_pr[0]:.2f} recall {osm_pr[1]:.2f}",
             f"  Wikivoyage keywords (build_destinations.py):      precision {wv_pr[0]:.2f} recall {wv_pr[1]:.2f}",
             "", "price level index (EU27 = 100): " + ", ".join(f"{c} {v['pli']}" for c, v in sorted(prices.items())),
             "busy months: " + "; ".join(f"{c} {v['busy_months']}" for c, v in sorted(season.items()))]
    text = "\n".join(lines)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/enrich_summary.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
