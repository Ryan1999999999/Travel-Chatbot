"""Tests for src/dates.py. "Today" is fixed to Saturday 5 December 2026 so results never change.

    python -m unittest tests.test_dates -v
"""
import unittest
from datetime import date

from src.dates import extract_dates

TODAY = date(2026, 12, 5)  # a Saturday


def ext(text):
    return [{k: v for k, v in r.items() if k != "surface"} for r in extract_dates(text, today=TODAY)]


def one(text):
    r = ext(text)
    assert len(r) == 1, (text, r)
    return r[0]


class TestRelativeDays(unittest.TestCase):
    def test_tomorrow_all_languages(self):
        for t in ["Fama karhba disponible ghodwa ?", "un taxi demain matin", "a taxi tomorrow", "تاكسي غدوة"]:
            self.assertEqual(one(t)["start"], "2026-12-06", t)

    def test_after_tomorrow_not_tomorrow(self):
        r = ext("nheb n7ajez vol l Djerba ba3d ghodwa")
        self.assertEqual([x["start"] for x in r], ["2026-12-07"])

    def test_today(self):
        for t in ["Taks mahleh lyoum nokhrjou ?", "Chnowa ahwel l météo lyoum?", "Ta9s chmisa lyoum?"]:
            self.assertEqual(one(t)["start"], "2026-12-05", t)


class TestWeekdaysAndWeeks(unittest.TestCase):
    def test_weekday_is_next_occurrence(self):
        self.assertEqual(one("chambre l zouz nhar sebt f Sousse")["start"], "2026-12-12")  # today is Saturday
        self.assertEqual(one("el jaw f Rome nhar el a7ad?")["start"], "2026-12-06")
        self.assertEqual(one("une chambre ce vendredi")["start"], "2026-12-11")

    def test_jem3a_friday_vs_week(self):
        self.assertEqual(one("chambre l zouz nhar jem3a f Sousse disponible?")["start"], "2026-12-11")
        self.assertEqual(one("nheb nekri karhba f Djerba jem3a"), {"type": "duration", "days": 7})

    def test_weekend(self):
        r = one("bech tsob chta f Sousse el weekend hedha?")       # "tsob chta" = it rains, not winter
        self.assertEqual((r["start"], r["end"]), ("2026-12-05", "2026-12-06"))
        r = one("el hotel complet el weekend el jey?")
        self.assertEqual((r["start"], r["end"]), ("2026-12-12", "2026-12-13"))

    def test_tunisian_word_order(self):
        r = one("meteo f Londres el semaine hedhi")             # "this week", not a 7-day duration
        self.assertEqual((r["type"], r["start"], r["end"]), ("range", "2026-12-05", "2026-12-06"))
        self.assertEqual(one("Win machin lhad jay ?")["start"], "2026-12-06")   # real answer: next Sunday
        self.assertEqual(extract_dates("l semaine el jeya", today=TODAY)[0]["surface"], "semaine el jeya")

    def test_next_week_and_month(self):
        r = one("nheb aller-retour Tunis Marseille l semaine el jeya")
        self.assertEqual((r["start"], r["end"]), ("2026-12-07", "2026-12-13"))
        r = one("a room next month")
        self.assertEqual((r["start"], r["end"]), ("2027-01-01", "2027-01-31"))


class TestCalendarDates(unittest.TestCase):
    def test_day_month(self):
        self.assertEqual(one("nheb nchri billet tayara l Paris nhar 15 janvier")["start"], "2027-01-15")
        self.assertEqual(one("Is there still availability in Tabarka on May 1st?")["start"], "2027-05-01")
        self.assertEqual(one("mazel famma blasa f Tabarka nhar 1 mai?")["start"], "2027-05-01")
        self.assertEqual(one("Il y a une suite de disponible le 31 décembre ?")["start"], "2026-12-31")

    def test_ranges(self):
        for t in ["famma chambres fer8in f Hammamet men 10 l 15 juillet?",
                  "Il reste des chambres libres à Hammamet du 10 au 15 juillet ?",
                  "rooms from 10 to 15 july"]:
            r = one(t)
            self.assertEqual((r["type"], r["start"], r["end"]), ("range", "2027-07-10", "2027-07-15"), t)

    def test_month_alone_is_next_occurrence(self):
        r = one("Ahsen waket mtaa bhar howa juin")
        self.assertEqual((r["start"], r["end"]), ("2027-06-01", "2027-06-30"))
        self.assertEqual(one("9addech el lila f hotel f Djerba f aout?")["start"], "2027-08-01")
        self.assertEqual(one("avril behi l Rome?")["start"], "2027-04-01")

    def test_new_year(self):
        self.assertEqual(one("famma suite disponible lilet ras el 3am?")["start"], "2026-12-31")


class TestSeasonsAndEvents(unittest.TestCase):
    def test_winter_dialect(self):
        r = one("Ahsen wakt temchi fih l Ain drahem f chte")
        self.assertEqual((r["season"], r["start"], r["end"]), ("winter", "2026-12-01", "2027-02-28"))

    def test_rain_is_not_winter(self):
        self.assertEqual(ext("bech tsob chta f Sousse?"), [])

    def test_seasons(self):
        self.assertEqual(one("الربيع a7sin ta9is bich timchi ll touzer")["season"], "spring")
        self.assertEqual(one("famma vols rkhas l Dubai fel sif?")["season"], "summer")
        self.assertEqual(one("C'est une bonne idée d'aller à Istanbul en été ?")["season"], "summer")

    def test_ramadan(self):
        self.assertEqual(one("ramdhan behi lel safra l Tunis?")["type"], "event")


class TestDurations(unittest.TestCase):
    def test_durations(self):
        self.assertEqual(one("9adeh lezemny budget ta9ryban 5jours fi Istanbul ?"), {"type": "duration", "days": 5})
        self.assertEqual(one("Kadeh lezmni flouss l nharin f torkya"), {"type": "duration", "days": 2})
        self.assertEqual(one("9addech chambre single f Tunis l lilten?"), {"type": "duration", "nights": 2})
        self.assertEqual(one("Find me accommodation in Istanbul for 3 nights"), {"type": "duration", "nights": 3})
        self.assertEqual(one("Quel budget pour 10 jours en France ?"), {"type": "duration", "days": 10})


class TestNoFalsePositives(unittest.TestCase):
    def test_nothing_to_find(self):
        for t in ["Prix 1TND en USD", "Fama chambre a 2?", "B9adech samhni 2 byout ?", "9adeh lila ??",
                  "Mezelou yabtaw barcha les papiers ?", "May I pay by card?", "j'ai été à Sousse",
                  "Mon passeport expire bientôt", "Combien coûte le visa pour l'Italie ?",
                  "Fema byout fergha w b9adeh lila", "Chnowa lawrak lezma lel visa Schengen?"]:
            self.assertEqual(ext(t), [], t)

class TestNewFormats(unittest.TestCase):
    """Formats seen in the demo tests (7 December 2026)."""
    def test_numeric_range(self):
        for t in ["14/12-16/12", "du 14/12 au 16/12", "men 14/12 l 16/12"]:
            r = one(t)
            self.assertEqual((r["start"], r["end"]), ("2026-12-14", "2026-12-16"), t)

    def test_numeric_single_date_not_a_decimal(self):
        self.assertEqual(one("le 20/12")["start"], "2026-12-20")
        self.assertEqual(ext("3.5 TND"), [])

    def test_range_over_two_month_words(self):
        r = one("14 decembre 7ata l 19 decembre")
        self.assertEqual((r["start"], r["end"]), ("2026-12-14", "2026-12-19"))
        r = one("du 28 juin au 3 juillet")
        self.assertEqual((r["start"], r["end"]), ("2027-06-28", "2027-07-03"))

    def test_next_week_arabizi_spelling(self):
        r = one("chnowa ta9ss f hamamet jm3a jeya")
        self.assertEqual((r["start"], r["end"]), ("2026-12-07", "2026-12-13"))


if __name__ == "__main__":
    unittest.main()
