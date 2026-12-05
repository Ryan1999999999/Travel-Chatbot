"""Module 5 - external APIs: weather (Open-Meteo) and currency exchange (ExchangeRate-API open endpoint).

No API key needed. Both services require attribution: show ATTRIBUTION in the interface and README.
Standard library only (urllib), with a small in-memory cache so repeated questions do not call the API again.

Functions return plain dicts; the LLM (module 5, response generation) turns them into a sentence in the
user's language.

Quick test from the project root:
    python -m src.apis Djerba
    python -m src.apis Paris EUR TND
"""
import json
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta

ATTRIBUTION = [
    "Weather data by Open-Meteo.com (CC BY 4.0)",
    "Rates By Exchange Rate API (https://www.exchangerate-api.com)",
]
TIMEOUT_S = 5


class ApiError(Exception):
    """Raised when an API is unreachable or returns an unexpected answer."""


# ---------------------------------------------------------------- HTTP + cache
_cache: dict[str, tuple[float, dict]] = {}


def _get_json(url: str, params: dict, ttl_s: int) -> dict:
    """GET url?params, parse JSON, cache the result for ttl_s seconds."""
    full = f"{url}?{urllib.parse.urlencode(params)}"
    hit = _cache.get(full)
    if hit and time.time() - hit[0] < ttl_s:
        return hit[1]
    try:
        req = urllib.request.Request(full, headers={"User-Agent": "travel-chatbot-student-project"})
        with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:  # network error, timeout, bad JSON
        raise ApiError(f"request failed: {url} ({e})") from e
    _cache[full] = (time.time(), data)
    return data


# ---------------------------------------------------------------- geocoding
def geocode(place: str, lang: str = "fr", country_code: str = "") -> dict:
    """City name -> {name, country, lat, lon}. Raises ApiError if nothing is found.

    Always pass the canonical name and country from src/places.py, never the raw user text:
    without a country, "soussa" matched Soussac (France)."""
    params = {"name": place, "count": 1, "language": lang, "format": "json"}
    if country_code:
        params["countryCode"] = country_code
    data = _get_json("https://geocoding-api.open-meteo.com/v1/search", params, ttl_s=30 * 24 * 3600)
    results = data.get("results") or []
    if not results:
        raise ApiError(f"place not found: {place!r}")
    r = results[0]
    return {"name": r["name"], "country": r.get("country", ""), "lat": r["latitude"], "lon": r["longitude"]}


# ---------------------------------------------------------------- weather
# WMO weather codes used by Open-Meteo -> short English description (the LLM translates).
WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "fog",
    51: "light drizzle", 53: "drizzle", 55: "dense drizzle", 61: "light rain", 63: "rain", 65: "heavy rain",
    66: "freezing rain", 67: "freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
    80: "rain showers", 81: "rain showers", 82: "violent rain showers", 85: "snow showers", 86: "snow showers",
    95: "thunderstorm", 96: "thunderstorm with hail", 99: "thunderstorm with hail",
}


def _locate(place: str, lang: str, country_code: str, coords) -> dict:
    """Known coordinates (from src/places.py) skip the geocoder; otherwise geocode name + country."""
    if coords:
        return {"name": place, "country": country_code, "lat": coords[0], "lon": coords[1]}
    return geocode(place, lang, country_code)


def get_weather(place: str, days: int = 3, lang: str = "fr", country_code: str = "", coords=None) -> dict:
    """Current weather + daily forecast for `days` days (1-16). Intent: meteo_prevision."""
    loc = _locate(place, lang, country_code, coords)
    data = _get_json("https://api.open-meteo.com/v1/forecast", {
        "latitude": loc["lat"], "longitude": loc["lon"],
        "current": "temperature_2m,weather_code,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        "timezone": "auto", "forecast_days": max(1, min(days, 16)),
    }, ttl_s=30 * 60)
    cur, d = data["current"], data["daily"]
    return {
        "place": loc,
        "now": {"temp_c": cur["temperature_2m"], "sky": WMO.get(cur["weather_code"], "unknown"),
                "wind_kmh": cur["wind_speed_10m"]},
        "forecast": [
            {"date": d["time"][i], "sky": WMO.get(d["weather_code"][i], "unknown"),
             "min_c": d["temperature_2m_min"][i], "max_c": d["temperature_2m_max"][i],
             "rain_prob_pct": d["precipitation_probability_max"][i]}
            for i in range(len(d["time"]))
        ],
    }


def get_climate(place: str, lang: str = "fr", country_code: str = "", coords=None) -> dict:
    """Monthly averages over the last full year (archive API). Intents: climat_general, meilleure_periode."""
    loc = _locate(place, lang, country_code, coords)
    year = date.today().year - 1
    data = _get_json("https://archive-api.open-meteo.com/v1/archive", {
        "latitude": loc["lat"], "longitude": loc["lon"],
        "start_date": f"{year}-01-01", "end_date": f"{year}-12-31",
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum", "timezone": "auto",
    }, ttl_s=30 * 24 * 3600)
    d = data["daily"]
    months = []
    for m in range(1, 13):
        idx = [i for i, t in enumerate(d["time"]) if int(t[5:7]) == m]
        tmax = [d["temperature_2m_max"][i] for i in idx if d["temperature_2m_max"][i] is not None]
        tmin = [d["temperature_2m_min"][i] for i in idx if d["temperature_2m_min"][i] is not None]
        rain = [d["precipitation_sum"][i] for i in idx if d["precipitation_sum"][i] is not None]
        months.append({
            "month": m,
            "avg_max_c": round(sum(tmax) / len(tmax), 1) if tmax else None,
            "avg_min_c": round(sum(tmin) / len(tmin), 1) if tmin else None,
            "rain_mm": round(sum(rain), 1) if rain else None,
        })
    return {"place": loc, "reference_year": year, "months": months}


# ---------------------------------------------------------------- currency
# Words users type -> ISO code. Ambiguous words (dirham: MAD or AED) map to the most likely one for
# Tunisian travellers; module 4 can refine with the destination country.
CURRENCY_ALIASES = {
    "TND": ["tnd", "dt", "dinar", "dinars", "dinar tunisien", "دينار", "dinero tunisino"],
    "EUR": ["eur", "euro", "euros", "€", "ouro", "يورو", "أورو"],
    "USD": ["usd", "dollar", "dollars", "$", "dolar", "دولار"],
    "GBP": ["gbp", "livre sterling", "pound", "pounds", "sterling", "£", "جنيه إسترليني"],
    "MAD": ["mad", "dirham", "dirhams", "dirham marocain", "درهم"],
    "AED": ["aed", "dirham emirati", "dirham des emirats"],
    "TRY": ["try", "lira", "livre turque", "lira turque", "ليرة"],
    "SAR": ["sar", "riyal", "riyal saoudien", "ريال"],
    "CHF": ["chf", "franc suisse", "francs suisses"],
    "CAD": ["cad", "dollar canadien"],
    "EGP": ["egp", "livre egyptienne", "جنيه مصري"],
    "DZD": ["dzd", "dinar algerien"],
    "LYD": ["lyd", "dinar libyen"],
}
_ALIAS_TO_CODE = {a: code for code, aliases in CURRENCY_ALIASES.items() for a in aliases}


def resolve_currency(word: str) -> str | None:
    """'euro' -> 'EUR', 'dinar' -> 'TND', 'USD' -> 'USD'; None if unknown."""
    w = word.strip().lower()
    return _ALIAS_TO_CODE.get(w) or (w.upper() if w.upper() in CURRENCY_ALIASES else None)


def get_rate(base: str, target: str) -> dict:
    """Exchange rate base -> target, updated once a day. Intent: taux_change."""
    base, target = base.upper(), target.upper()
    data = _get_json(f"https://open.er-api.com/v6/latest/{base}", {}, ttl_s=6 * 3600)
    if data.get("result") != "success":
        raise ApiError(f"exchange rate API error for {base}: {data.get('error-type', 'unknown')}")
    if target not in data["rates"]:
        raise ApiError(f"currency not supported: {target}")
    return {"base": base, "target": target, "rate": data["rates"][target],
            "updated": data.get("time_last_update_utc", "")}


def convert(amount: float, base: str, target: str) -> dict:
    """amount in base -> amount in target."""
    r = get_rate(base, target)
    return {**r, "amount": amount, "converted": round(amount * r["rate"], 2)}


# ---------------------------------------------------------------- manual test
if __name__ == "__main__":
    import sys
    from src.places import find_places
    typed = sys.argv[1] if len(sys.argv) > 1 else "Djerba"
    base, target = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("EUR", "TND")
    found = find_places(typed)
    if not found:
        sys.exit(f"module 4 does not know {typed!r}: add it to PLACES in src/places.py")
    p = found[0]
    print(f"module 4: {typed!r} -> {p['name']} ({p['country']}, {p['match']} match), geocoded as {p['geocode_name']!r}")
    place, cc, xy = p["geocode_name"], p["country"], p["coords"]
    t0 = time.perf_counter()
    w = get_weather(place, country_code=cc, coords=xy)
    print(f"\n== Weather in {w['place']['name']}, {w['place']['country']} ==")
    print(f"now: {w['now']['temp_c']} °C, {w['now']['sky']}, wind {w['now']['wind_kmh']} km/h")
    for f in w["forecast"]:
        print(f"  {f['date']}: {f['sky']}, {f['min_c']}-{f['max_c']} °C, rain {f['rain_prob_pct']} %")
    c = get_climate(place, country_code=cc, coords=xy)
    hottest = max(c["months"], key=lambda m: m["avg_max_c"] or -99)
    print(f"\n== Climate {c['reference_year']} == hottest month: {hottest['month']} ({hottest['avg_max_c']} °C avg max)")
    for m in c["months"]:
        print(f"  month {m['month']:2d}: {m['avg_min_c']}-{m['avg_max_c']} °C, {m['rain_mm']} mm")
    r = convert(100, base, target)
    print(f"\n== Currency == 100 {base} = {r['converted']} {target} (rate {r['rate']}, {r['updated']})")
    print(f"\ntotal: {time.perf_counter() - t0:.2f} s (first call, no cache)")
    t1 = time.perf_counter()
    get_weather(place, country_code=cc, coords=xy); convert(100, base, target)
    print(f"same calls again: {time.perf_counter() - t1:.4f} s (cache)")
    print("\n" + "\n".join(ATTRIBUTION))
