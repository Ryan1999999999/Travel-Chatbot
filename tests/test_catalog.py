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


def test_suggestion_follows_the_season():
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
