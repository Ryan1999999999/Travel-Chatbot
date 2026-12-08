"""Tests of the enrichment parsers (Eurostat JSON-stat, OSM counts) and of their use by the chatbot, with
responses written in the APIs' formats (no network).
    python -m pytest tests/test_enrich.py -q
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import enrich_destinations as E  # noqa: E402


def test_jsonstat_flattening():
    js = {"id": ["freq", "geo", "time"], "size": [1, 2, 3],
          "dimension": {"freq": {"category": {"index": {"M": 0}}},
                        "geo": {"category": {"index": {"FR": 0, "EL": 1}}},
                        "time": {"category": {"index": {"2024-01": 0, "2024-02": 1, "2024-03": 2}}}},
          "value": {"0": 10, "2": 30, "4": 50}}                  # flat = geo * 3 + time
    rows = list(E.jsonstat_rows(js))
    assert ({"freq": "M", "geo": "FR", "time": "2024-01"}, 10) in rows
    assert ({"freq": "M", "geo": "FR", "time": "2024-03"}, 30) in rows
    assert ({"freq": "M", "geo": "EL", "time": "2024-02"}, 50) in rows
    assert len(rows) == 3                                      # missing values are skipped


def test_seasonality_busy_and_quiet_months():
    nights = [5, 5, 6, 8, 9, 12, 20, 21, 10, 7, 5, 5]          # a summer destination
    rows = [(f"{y}-{m:02d}", n) for y in (2024, 2025) for m, n in zip(range(1, 13), nights)]
    s = E.seasonality_from_rows(rows)
    assert s["peak_month"] == 8 and set(s["busy_months"]) == {6, 7, 8} and 1 in s["quiet_months"]
    assert abs(sum(s["monthly_share_pct"]) - 100) < 0.5
    assert E.month_of("2025M07") == 7 and E.month_of("2025-07") == 7


def test_osm_tags_thresholds():
    counts = {"beaches": 12, "museums": 2, "historic": 20, "peaks": 1, "nature_reserves": 0, "bars": 40,
              "malls_markets": 6}
    assert set(E.osm_tags(counts)) == {"beach", "culture", "shopping"}    # culture through the 20 historic sites


def test_osm_response_parsing(monkeypatch):
    totals = [12, 3, 20, 0, 1, 150, 2, 4]
    elements = [{"type": "count", "id": 0, "tags": {"total": str(n)}} for n in totals]
    elements += [{"type": "node", "tags": {"name": "Ribat", "name:en": "Ribat of Sousse"}},
                 {"type": "way", "tags": {"name": "Medina"}}]
    monkeypatch.setattr(E, "http_json", lambda url, data=None, **k: {"elements": elements})
    o = E.osm_city(35.8, 10.6)
    assert o["counts"]["beaches"] == 12 and o["counts"]["malls_markets"] == 6      # malls + markets
    assert o["attractions"] == ["Ribat of Sousse", "Medina"]


def test_chatbot_uses_enrichment(monkeypatch):
    from src import destinations as D
    kb = {
        "Greece": {"name": "Greece", "country": "GR", "kind": "country", "tags": ["beach"], "trip_types": ["budget"],
                   "dishes": ["gyros"], "activities": [], "climate": {},
                   "enrich": {"prices": {"pli": 80.0, "year": "2024"}, "season": {"busy_months": [7, 8],
                              "quiet_months": [1, 2]}, "country_facts": {"capital": "Athens", "currencies": ["EUR"],
                              "official_languages": ["Greek"]}, "unesco_sites": ["Acropolis of Athens"]}},
        "Switzerland": {"name": "Switzerland", "country": "CH", "kind": "country", "tags": ["beach"],
                        "trip_types": ["budget"], "dishes": [], "activities": [], "climate": {},
                        "enrich": {"prices": {"pli": 160.0, "year": "2024"}}},
        "Athens": {"name": "Athens", "country": "GR", "kind": "city", "tags": ["culture"], "trip_types": [],
                   "dishes": [], "activities": [], "climate": {},
                   "enrich": {"osm": {"attractions": ["Parthenon"]}, "unesco_sites_nearby": ["Acropolis of Athens"]}},
    }
    monkeypatch.setattr(D, "_kb", lambda: kb)
    info = D.place_info("Athens")
    assert info["activities"] == ["Parthenon"] and info["unesco_world_heritage"] == ["Acropolis of Athens"]
    assert "below the EU average" in info["price_level"] and info["busy_months"] == [7, 8]   # inherited
    s = D.suggest(["beach"], ["budget"], {8})
    assert s["abroad"][0]["place"] == "Greece"                    # cheaper than Switzerland
    assert "high season (crowded)" in s["abroad"][0]["why"]
