"""Offline tests for src/apis.py: the HTTP call is replaced by fake answers, so no network is needed.

Run from the project root:
    python -m unittest tests.test_apis -v
"""
import unittest
from unittest.mock import patch

from src import apis

FAKE_GEO = {"results": [{"name": "Djerba", "country": "Tunisie", "latitude": 33.8, "longitude": 10.85}]}
FAKE_FORECAST = {
    "current": {"temperature_2m": 19.5, "weather_code": 1, "wind_speed_10m": 14.0},
    "daily": {"time": ["2026-12-05", "2026-12-06"], "weather_code": [1, 61],
              "temperature_2m_max": [20.1, 18.0], "temperature_2m_min": [12.3, 11.0],
              "precipitation_probability_max": [5, 70]},
}
FAKE_ARCHIVE = {"daily": {"time": ["2025-01-01", "2025-01-02", "2025-07-01"],
                          "temperature_2m_max": [16.0, 18.0, 34.0], "temperature_2m_min": [8.0, 10.0, 25.0],
                          "precipitation_sum": [2.0, 0.0, 0.0]}}
FAKE_RATES = {"result": "success", "time_last_update_utc": "Sat, 05 Dec 2026 00:02:31 +0000",
              "rates": {"TND": 3.4, "USD": 1.08}}


def fake_get_json(url, params, ttl_s):
    if "geocoding" in url:
        return FAKE_GEO if params["name"].lower() != "nowhere" else {}
    if "archive" in url:
        return FAKE_ARCHIVE
    if "forecast" in url:
        return FAKE_FORECAST
    if "er-api" in url:
        return FAKE_RATES
    raise AssertionError(url)


@patch("src.apis._get_json", side_effect=fake_get_json)
class TestApis(unittest.TestCase):
    def test_geocode(self, _):
        self.assertEqual(apis.geocode("Djerba")["country"], "Tunisie")

    def test_geocode_unknown_place(self, _):
        with self.assertRaises(apis.ApiError):
            apis.geocode("nowhere")

    def test_weather(self, _):
        w = apis.get_weather("Djerba", days=2)
        self.assertEqual(w["now"]["sky"], "mainly clear")
        self.assertEqual(w["forecast"][1]["sky"], "light rain")
        self.assertEqual(w["forecast"][1]["rain_prob_pct"], 70)

    def test_known_coords_skip_geocoding(self, mock):
        w = apis.get_weather("Aïn Draham", country_code="TN", coords=(36.78, 8.69))
        self.assertEqual(w["place"]["lat"], 36.78)
        self.assertFalse(any("geocoding" in c.args[0] for c in mock.call_args_list))

    def test_climate_monthly_average(self, _):
        c = apis.get_climate("Djerba")
        jan, jul = c["months"][0], c["months"][6]
        self.assertEqual(jan["avg_max_c"], 17.0)   # mean of 16 and 18
        self.assertEqual(jan["rain_mm"], 2.0)      # sum
        self.assertEqual(jul["avg_max_c"], 34.0)
        self.assertIsNone(c["months"][2]["avg_max_c"])  # no data for March

    def test_convert(self, _):
        r = apis.convert(100, "eur", "tnd")
        self.assertEqual(r["converted"], 340.0)

    def test_unsupported_currency(self, _):
        with self.assertRaises(apis.ApiError):
            apis.get_rate("EUR", "XYZ")

    def test_resolve_currency(self, _):
        self.assertEqual(apis.resolve_currency("Euro"), "EUR")
        self.assertEqual(apis.resolve_currency("dinar"), "TND")
        self.assertEqual(apis.resolve_currency("دولار"), "USD")
        self.assertEqual(apis.resolve_currency("chf"), "CHF")
        self.assertIsNone(apis.resolve_currency("bitcoin"))


if __name__ == "__main__":
    unittest.main()
