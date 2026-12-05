"""Tests for src/places.py, built from real form answers. No network needed.

    python -m unittest tests.test_places -v
"""
import unittest

from src.places import find_places, normalize


def names(text):
    return [p["name"] for p in find_places(text)]


class TestFindPlaces(unittest.TestCase):
    # --- the spellings that broke the geocoder
    def test_spellings_from_the_form(self):
        self.assertEqual(names("python -m src.apis touzer"), ["Tozeur"])
        self.assertEqual(names("Wa9tech nemchi l jandouba"), ["Jendouba"])
        self.assertEqual(names("Ahsen wakt temchi fih l Ain drahem f chte"), ["Aïn Draham"])
        self.assertEqual(names("Enehou ahsen hotel fi soussa"), ["Sousse"])

    def test_real_answers(self):
        self.assertEqual(names("Kifech nemchi l djerba"), ["Djerba"])
        self.assertEqual(names("Enehou arkhes hotel fi istanbul"), ["Istanbul"])
        self.assertEqual(names("9adech nhez flous m3aya l fransa"), ["France"])
        self.assertEqual(names("Kadeh lezmni flouss l nharin f torkya"), ["Turkey"])
        self.assertEqual(names("Famma vol direct men Tunis l Paris ?W9adech soum billet?"), ["Tunis", "Paris"])
        self.assertEqual(names("Chnwa ahsen hôtel fl hammamet w9adech la nuit ?"), ["Hammamet"])
        self.assertEqual(names("Win najem nal9a hôtel rkhiiss f Mexique ?"), ["Mexico"])
        self.assertEqual(names("Fama train mn suisse l franca?"), ["Switzerland", "France"])

    def test_glued_prepositions(self):
        self.assertEqual(names("wakteh tansa7ni nsefer lcanada"), ["Canada"])
        self.assertEqual(names("nheb nemchi ldjerba"), ["Djerba"])
        self.assertEqual(names("الربيع a7sin ta9is bich timchi ll touzer"), ["Tozeur"])
        self.assertEqual(names("نحب نمشي لجربة"), ["Djerba"])

    def test_arabic_script(self):
        self.assertEqual(names("ما هو مناخ توزر بشكل عام؟"), ["Tozeur"])
        self.assertEqual(names("هل الرياح قوية في بنزرت عادة؟"), ["Bizerte"])
        self.assertEqual(names("ما متوسط درجة الحرارة في سوسة؟"), ["Sousse"])

    def test_multiword_places(self):
        self.assertEqual(names("famma maison d'hote f sidi bou said?"), ["Sidi Bou Saïd"])
        self.assertEqual(names("excursion l ksar ghilane"), ["Ksar Ghilane"])

    def test_fuzzy_typo(self):
        hit = find_places("nheb nemchi l hammamett")[0]
        self.assertEqual((hit["name"], hit["match"]), ("Hammamet", "fuzzy"))

    # --- what must NOT be a place
    def test_no_false_positives(self):
        for text in ["Fama taxi mel matar ? W b9adech", "9adeh lila ??", "Chnowa lawrak lezma lel visa Schengen?",
                     "Wakteh yji train?", "Kadech aandek flous ??", "Mchit l sfara lyoum?",
                     "Is breakfast included?", "Quel est le prix d'une chambre double ?", "aatini aswem les hotels"]:
            self.assertEqual(names(text), [], text)

    def test_country_gives_weather_city(self):
        p = find_places("l9alli hotel f torkya")[0]
        self.assertEqual((p["kind"], p["geocode_name"], p["country"]), ("country", "Istanbul", "TR"))

    def test_ambiguity_flag(self):
        self.assertTrue(find_places("Anehou ahsen hotel f tounes")[0]["ambiguous"])

    def test_normalize(self):
        self.assertEqual(normalize("Hôtel à TOZEUR !"), "hotel a tozeur")
        self.assertEqual(normalize("سوسة؟"), "سوسه")


if __name__ == "__main__":
    unittest.main()
