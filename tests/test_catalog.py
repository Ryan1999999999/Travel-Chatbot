"""Tests of the simulated catalogue and of the currency/amount parsing used by the pipeline (no network, no model).
    python -m pytest tests/test_catalog.py -q
"""
from datetime import date

from src.catalog import lookup
from src.dates import extract_dates
from src.pipeline import Pipeline
from src.places import find_places

TODAY = date(2026, 12, 5)


def q(sub, text):
    return lookup(sub, find_places(text), extract_dates(text, today=TODAY))


def test_hotel_price_with_dates_gives_total():
    d = q("prix_disponibilite", "9adech lila f hotel f hammamet men 10 l 15 juillet")
    assert d["simulated"] and d["nights"] == 5
    assert d["total_tnd_per_room"]["Les Orangers Bleus"] == 260 * 5


def test_hotel_price_without_dates_asks_for_them():
    assert q("prix_disponibilite", "9adech lila f hotel f djerba")["missing"] == ["dates"]


def test_hotel_without_place_asks_for_it():
    assert q("recherche_hotel", "nheb hotel behi")["missing"] == ["place"]


def test_flight_route_order():
    d = q("vols", "Famma vol direct men Tunis l Paris")
    assert d["route"] == "Tunis -> Paris" and len(d["flights"]) == 2


def test_unknown_route_says_no_data():
    assert "no_data" in q("vols", "vol men Tunis l Tokyo")


def test_visa_never_invents_rules():
    d = q("formalites_visa", "Chnowa lawrak lezma lel visa Schengen?")
    assert "no_data" in d and "where_to_check" in d


def test_duration_in_nights():
    d = q("cout_estime", "lilten f istanbul")
    assert d["days"] == 2 and d["total_tnd_per_person"]["budget"] == 500


def test_amount_and_currencies():
    f = Pipeline._amount_and_currencies
    assert f("9adech 100dt b euro") == (100.0, ["TND", "EUR"])
    assert f("Prix 1TND en USD") == (1.0, ["TND", "USD"])
    assert f("9adeh le taux de change tawa?") == (None, [])      # "9adeh" is a word, not an amount


def test_suggestion_follows_the_season(monkeypatch):
    from src import destinations
    monkeypatch.setattr(destinations, "_kb", lambda: {})       # fallback catalogue (no knowledge base)
    d = q("suggestion_destination", "quelle est la meilleure destination pour l'été 2027")
    assert d["period"] == "summer" and "summer / beach" in d["ideas_by_theme"]
    assert "winter / desert" not in d["ideas_by_theme"]


def test_climate_covers_every_month_of_the_period(monkeypatch):
    from src import apis
    monkeypatch.setattr(apis, "get_climate", lambda place, **k: {"reference_year": 2025, "months": [
        {"month": m, "avg_max_c": 20, "avg_min_c": 10, "rain_mm": 5} for m in range(1, 13)]})
    text = "climat en turquie l'été"
    d = Pipeline._climate(Pipeline.__new__(Pipeline), find_places(text)[0], extract_dates(text, today=TODAY))
    assert [m["month"] for m in d["monthly_climate_2025"]] == ["June", "July", "August"]
    assert d["weather_measured_in"] == "Istanbul"           # a country is measured in one city: say which


# ---------------------------------------------------------------- destination knowledge base + preferences
def _kb_entry(name, cc, kind, tags, trips, dishes=(), beach=(), sights=()):
    return {"name": name, "country": cc, "kind": kind, "tags": list(tags), "trip_types": list(trips),
            "dishes": list(dishes), "activities": [f"visit {name}"], "description": "", "source": None,
            "climate": {"beach_months": list(beach), "sightseeing_months": list(sights)}}


KB = {e["name"]: e for e in [
    _kb_entry("Djerba", "TN", "city", ["beach", "relax"], ["honeymoon"], beach=[6, 7, 8]),
    _kb_entry("Tozeur", "TN", "city", ["desert"], ["adventure"], sights=[1, 2, 12]),
    _kb_entry("Tunisia", "TN", "country", ["beach"], [], dishes=["couscous", "brik"], beach=[6, 7, 8]),
    _kb_entry("Turkey", "TR", "country", ["beach", "culture"], ["honeymoon"], dishes=["baklava"], beach=[7, 8]),
    _kb_entry("Istanbul", "TR", "city", ["culture"], ["honeymoon"], sights=[4, 5]),
]}


def test_trip_preferences():
    from src.trip import extract_preferences
    p = extract_preferences("win nemchi l chahr el 3sal fel sif? nheb blasa hedya 3al bhar")
    assert p["trip_types"] == ["honeymoon"] and set(p["tags"]) == {"beach", "relax"} and not p["food"]
    assert extract_preferences("chnowa akla mechhoura f torkya")["food"]
    assert extract_preferences("where can i have a calm trip?")["tags"] == ["relax"]


def test_suggest_honeymoon_summer(monkeypatch):
    from src import destinations
    monkeypatch.setattr(destinations, "_kb", lambda: KB)
    s = destinations.suggest(["beach"], ["honeymoon"], {6, 7, 8})
    assert s["in_tunisia"][0]["place"] == "Djerba"
    assert all(x["place"] != "Tunisia" for x in s["in_tunisia"])          # the home country is not a suggestion
    assert [x["country"] for x in s["abroad"]] == ["TR"]                   # one entry per foreign country


def test_city_inherits_country_dishes(monkeypatch):
    from src import destinations
    monkeypatch.setattr(destinations, "_kb", lambda: KB)
    info = destinations.place_info("Djerba")
    assert info["dishes"] == ["couscous", "brik"] and info["dishes_of"] == "Tunisia"


def test_honeymoon_arabizi_spellings():
    from src.trip import extract_preferences
    for q in ["win nemchi f chehar la3ssal f aout?", "chhar l3sal", "chahr el asal", "chehr la3sel", "honey moon"]:
        assert "honeymoon" in extract_preferences(q)["trip_types"], q
    assert extract_preferences("fel chahr el jay")["trip_types"] == []        # "next month", not a honeymoon


def test_mixed_script_check():
    from src.llm import mixed_script
    assert mixed_script("F aout tnjim temchi l Djerba, إذا تحب تخرج برّا", "tn_lat")
    assert not mixed_script("F aout tnjim temchi l Djerba, 30 °C, 540 TND", "tn_lat")
    assert not mixed_script("في أوت الطقس 30 °C", "tn_ar")                     # Arabic answers are not checked
