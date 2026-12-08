"""Module 5 - SIMULATED agency catalogue: the offers a real agency would read from its own booking system.

There is no free live API for Tunisian hotels, louages or flight prices, so the agency's offers are simulated.
Everything returned here carries "simulated": True and the interface shows "offres simulées (démo)".
Hotel and airline names are invented on purpose (no real business is quoted with invented prices).
Prices are plausible orders of magnitude in TND (2026), not quotes.

    from src.catalog import lookup
    lookup("prix_disponibilite", places=[...], dates=[...])  -> dict for the LLM (DATA)
Destination suggestions, activities and dishes come first from the real destination knowledge base
(src/destinations.py, Wikivoyage + Open-Meteo, NOT simulated); the hand-written lists below are only the fallback
when the base is missing or has nothing for the place.
"""
from datetime import date

from src import destinations

SIM = {"simulated": True, "source": "agency catalogue (demo data)"}

HOTELS = {
    "Sousse": [{"hotel": "Hôtel Jasmin Bleu", "stars": 4, "price_tnd_night": 180, "board": "demi-pension",
                "services": ["piscine", "plage privée", "wifi", "parking"], "view": "vue mer (supplément 25 TND)"},
               {"hotel": "Dar El Medina Sousse", "stars": 3, "price_tnd_night": 95, "board": "petit-déjeuner",
                "services": ["wifi", "terrasse"], "view": "vue médina"}],
    "Hammamet": [{"hotel": "Les Orangers Bleus", "stars": 5, "price_tnd_night": 260, "board": "all inclusive",
                  "services": ["piscine", "spa", "plage privée", "club enfants", "wifi"], "view": "vue mer"},
                 {"hotel": "Résidence Yasmine Garden", "stars": 3, "price_tnd_night": 110, "board": "demi-pension",
                  "services": ["piscine", "wifi"], "view": "vue jardin"}],
    "Djerba": [{"hotel": "Djerba Sable d'Or", "stars": 4, "price_tnd_night": 210, "board": "pension complète",
                "services": ["piscine", "plage privée", "spa", "wifi"], "view": "vue mer"},
               {"hotel": "Houch El Djerbi", "stars": 2, "price_tnd_night": 85, "board": "petit-déjeuner",
                "services": ["patio", "wifi", "vélos"], "view": "vue patio"}],
    "Tozeur": [{"hotel": "Oasis des Palmes", "stars": 4, "price_tnd_night": 170, "board": "demi-pension",
                "services": ["piscine", "excursions désert", "wifi"], "view": "vue palmeraie"}],
    "Tabarka": [{"hotel": "Corail de Tabarka", "stars": 4, "price_tnd_night": 160, "board": "demi-pension",
                 "services": ["piscine", "plongée", "wifi"], "view": "vue mer"}],
    "Aïn Draham": [{"hotel": "Chalet des Chênes", "stars": 3, "price_tnd_night": 120, "board": "demi-pension",
                    "services": ["cheminée", "randonnées", "wifi"], "view": "vue forêt"}],
    "Tunis": [{"hotel": "Hôtel Médina Centre", "stars": 3, "price_tnd_night": 130, "board": "petit-déjeuner",
               "services": ["wifi", "parking", "navette aéroport (20 TND)"], "view": "vue ville"}],
    "Monastir": [{"hotel": "Ribat Beach", "stars": 4, "price_tnd_night": 175, "board": "all inclusive",
                  "services": ["piscine", "plage", "wifi"], "view": "vue mer"}],
    "Mahdia": [{"hotel": "Cap Mahdia", "stars": 4, "price_tnd_night": 165, "board": "demi-pension",
                "services": ["piscine", "plage privée", "wifi"], "view": "vue mer"}],
    "Istanbul": [{"hotel": "Bosphorus Pearl", "stars": 4, "price_tnd_night": 290, "board": "petit-déjeuner",
                  "services": ["wifi", "hammam"], "view": "vue ville"}],
    "Paris": [{"hotel": "Hôtel Lumière Montparnasse", "stars": 3, "price_tnd_night": 420, "board": "chambre seule",
               "services": ["wifi"], "view": "vue rue"}],
}

FLIGHTS = {  # (origin, destination) -> offers, round trip
    ("Tunis", "Paris"): [{"airline": "Carthage Air", "direct": True, "duration": "2h20", "round_trip_from_tnd": 690},
                         {"airline": "MedSky", "direct": True, "duration": "2h25", "round_trip_from_tnd": 540}],
    ("Tunis", "Marseille"): [{"airline": "MedSky", "direct": True, "duration": "1h40", "round_trip_from_tnd": 480}],
    ("Tunis", "Lyon"): [{"airline": "Carthage Air", "direct": True, "duration": "2h00", "round_trip_from_tnd": 560}],
    ("Tunis", "Nice"): [{"airline": "MedSky", "direct": True, "duration": "1h45", "round_trip_from_tnd": 520}],
    ("Tunis", "Istanbul"): [{"airline": "Bosphorus Wings", "direct": True, "duration": "2h45",
                             "round_trip_from_tnd": 820}],
    ("Tunis", "Rome"): [{"airline": "Carthage Air", "direct": True, "duration": "1h20", "round_trip_from_tnd": 610}],
    ("Tunis", "Dubai"): [{"airline": "Gulf Star", "direct": False, "duration": "7h50 (1 escale)",
                          "round_trip_from_tnd": 1650}],
    ("Tunis", "Djerba"): [{"airline": "Carthage Air", "direct": True, "duration": "1h05", "round_trip_from_tnd": 260}],
    ("Tunis", "Tozeur"): [{"airline": "Carthage Air", "direct": True, "duration": "1h10", "round_trip_from_tnd": 280}],
}
FLIGHT_INFO = {"check_in": "arrive at the airport 2 hours before an international flight, 1 hour before a "
                           "domestic one", "baggage": "23 kg in hold + 8 kg cabin on the agency's offers"}

GROUND = {  # Tunisian intercity transport, one way
    ("Tunis", "Sousse"): {"train": {"duration": "2h00", "price_tnd": 13}, "louage": {"duration": "1h45", "price_tnd": 14},
                          "bus": {"duration": "2h15", "price_tnd": 12}},
    ("Tunis", "Hammamet"): {"louage": {"duration": "1h00", "price_tnd": 8}, "bus": {"duration": "1h15", "price_tnd": 7}},
    ("Tunis", "Sfax"): {"train": {"duration": "3h30", "price_tnd": 22}, "louage": {"duration": "3h00", "price_tnd": 25},
                        "bus": {"duration": "4h00", "price_tnd": 20}},
    ("Tunis", "Djerba"): {"louage": {"duration": "6h30", "price_tnd": 45}, "bus": {"duration": "7h30", "price_tnd": 38}},
    ("Tunis", "Tozeur"): {"bus": {"duration": "7h00", "price_tnd": 40}, "louage": {"duration": "6h00", "price_tnd": 45}},
    ("Tunis", "Tabarka"): {"louage": {"duration": "3h00", "price_tnd": 20}, "bus": {"duration": "3h30", "price_tnd": 17}},
    ("Tunis", "Monastir"): {"train": {"duration": "2h45", "price_tnd": 16}, "louage": {"duration": "2h15", "price_tnd": 17}},
    ("Tunis", "Mahdia"): {"train": {"duration": "3h30", "price_tnd": 18}, "louage": {"duration": "2h45", "price_tnd": 20}},
    ("Sousse", "Monastir"): {"metro du Sahel": {"duration": "0h30", "price_tnd": 2}, "louage": {"duration": "0h25", "price_tnd": 3}},
}
TAXI = {  # airport -> centre
    "Tunis": {"route": "Tunis-Carthage airport -> Tunis centre", "taxi_price_tnd": "15-20", "duration_min": 20},
    "Djerba": {"route": "Djerba-Zarzis airport -> Houmt Souk", "taxi_price_tnd": "20-25", "duration_min": 15},
    "Monastir": {"route": "Monastir airport -> Monastir centre", "taxi_price_tnd": "10-15", "duration_min": 10},
    "Enfidha": {"route": "Enfidha airport -> Hammamet", "taxi_price_tnd": "60-80", "duration_min": 40},
}
CAR_RENTAL = {"economy": 110, "compact": 140, "SUV": 230}   # TND per day, 3+ days, unlimited km (demo)

ACTIVITIES = {
    "Djerba": ["Houmt Souk market", "El Ghriba synagogue", "Djerbahood street art", "flamingos at Ras Rmel"],
    "Tozeur": ["the palm grove by calèche", "Chebika and Tamerza oases", "Ong Jemel (film sets)", "Chott el Jerid"],
    "Sousse": ["the medina (UNESCO)", "the Ribat", "Sousse archaeological museum", "Port El Kantaoui marina"],
    "Hammamet": ["the medina and fort", "Yasmine Hammamet marina", "Dar Sebastian cultural centre"],
    "Tabarka": ["scuba diving", "the Genoese fort", "the Aiguilles rocks", "cork-oak forest walks"],
    "Aïn Draham": ["forest hiking", "Beni Mtir lake", "wild boar and deer watching"],
    "Tunis": ["the medina (UNESCO)", "the Bardo museum", "Sidi Bou Saïd", "Carthage ruins"],
    "Kairouan": ["the Great Mosque", "Aghlabid basins", "carpet workshops"],
    "El Jem": ["the Roman amphitheatre (UNESCO)"],
    "Istanbul": ["Hagia Sophia", "the Grand Bazaar", "a Bosphorus cruise"],
    "Paris": ["the Louvre", "Montmartre", "a Seine cruise"],
}
SUGGESTIONS = {
    "summer / beach": ["Djerba", "Hammamet", "Mahdia", "Tabarka"],
    "winter / desert": ["Tozeur", "Douz", "Ksar Ghilane"],
    "nature / mountains": ["Aïn Draham", "Tabarka", "Zaghouan"],
    "culture / history": ["Tunis", "Kairouan", "El Jem", "Sousse"],
    "abroad, no visa for Tunisians (check before booking)": ["Istanbul", "Marrakesh", "Cairo"],
}
DAILY_BUDGET_TND = {  # per person per day, excluding transport to the destination (demo estimates)
    "TN": {"budget": 120, "mid-range": 250, "comfort": 450},
    "FR": {"budget": 450, "mid-range": 800, "comfort": 1400},
    "TR": {"budget": 250, "mid-range": 450, "comfort": 800},
    "IT": {"budget": 400, "mid-range": 750, "comfort": 1300},
    "AE": {"budget": 500, "mid-range": 900, "comfort": 1600},
}
PAYMENT = {"methods": ["cash (TND)", "bank card", "bank transfer"], "instalments": "payment in 3 instalments "
           "without fees for packages above 1500 TND", "deposit": "30 % deposit at booking, balance 7 days before "
           "departure"}

TN_CITIES = {"Tunis", "Sousse", "Sfax", "Djerba", "Tozeur", "Tabarka", "Hammamet", "Monastir", "Mahdia"}


def _nights(dates: list[dict]) -> int | None:
    for d in dates:
        if d["type"] == "range" and d.get("start") and d.get("end"):
            return max(1, (date.fromisoformat(d["end"]) - date.fromisoformat(d["start"])).days)
        if d["type"] == "duration" and (d.get("nights") or d.get("days")):
            return int(d.get("nights") or d["days"])
    return None


def _route(places: list[dict], default_origin="Tunis"):
    names = [p["name"] for p in places]
    if len(names) >= 2:
        return names[0], names[1]
    if len(names) == 1:
        return default_origin, names[0]
    return None, None


def _months(dates: list[dict]) -> set[int]:
    """Every month covered by the dates (summer = 6, 7, 8)."""
    out = set()
    for d in dates:
        if d.get("start"):
            m, last = int(d["start"][5:7]), int((d.get("end") or d["start"])[5:7])
            while True:
                out.add(m)
                if m == last or len(out) == 12:
                    break
                m = m % 12 + 1
    return out


def lookup(sub: str, places: list[dict], dates: list[dict], prefs: dict | None = None) -> dict:
    """DATA for the intents without a live API. `places`/`dates` are module 4 outputs (already merged with the
    dialogue state), `prefs` the preferences of src/trip.py. Always returns a dict; missing information is
    listed under "missing"."""
    prefs = prefs or {}
    data = {"intent": sub}
    city = places[-1]["name"] if places else None
    country = places[-1]["country"] if places else None

    if sub in ("recherche_hotel", "prix_disponibilite", "services_equipements"):
        if not city:
            return {**data, "missing": ["place"]}
        offers = HOTELS.get(city)
        if not offers:
            return {**data, "place": city, "no_data": f"no hotel of the agency catalogue in {city}"}
        out = {**data, **SIM, "place": city, "hotels": offers}
        n = _nights(dates)
        if sub == "prix_disponibilite":
            if not dates:
                out["missing"] = ["dates"]
            else:
                out["availability"] = "rooms available on the requested dates (demo)"
                if n:
                    out["nights"] = n
                    out["total_tnd_per_room"] = {h["hotel"]: h["price_tnd_night"] * n for h in offers}
        return out

    if sub == "vols":
        origin, dest = _route(places)
        if not dest:
            return {**data, **FLIGHT_INFO, "missing": ["destination"]}
        offers = FLIGHTS.get((origin, dest)) or FLIGHTS.get((dest, origin))
        if not offers:
            return {**data, **FLIGHT_INFO, "route": f"{origin} -> {dest}",
                    "no_data": "no flight on this route in the agency catalogue"}
        return {**data, **SIM, **FLIGHT_INFO, "route": f"{origin} -> {dest}", "flights": offers}

    if sub == "train_bus_louage":
        origin, dest = _route(places)
        if not dest:
            return {**data, "missing": ["destination"]}
        modes = GROUND.get((origin, dest)) or GROUND.get((dest, origin))
        if not modes:
            return {**data, "route": f"{origin} -> {dest}", "no_data": "no ground transport data for this route"}
        return {**data, **SIM, "route": f"{origin} -> {dest}", "one_way": modes}

    if sub == "voiture_taxi":
        out = {**data, **SIM, "car_rental_tnd_per_day": CAR_RENTAL}
        if city and city in TAXI:
            out["airport_taxi"] = TAXI[city]
        return out

    if sub == "activites_visites":
        if not city:
            return {**data, "missing": ["place"]}
        info = destinations.place_info(city)
        if info and (info["activities"] or info["dishes"]):
            out = {**data, **info, "source": f"Wikivoyage: {info['source']}" if info.get("source") else "Wikivoyage",
                   "kb": True}
            if prefs.get("food"):
                out["focus"] = "the user asks about food: answer with the dishes"
            return out
        acts = ACTIVITIES.get(city)
        return {**data, **SIM, "place": city, "activities": acts} if acts else \
            {**data, "place": city, "no_data": f"no activity list for {city} in the agency catalogue"}

    if sub == "suggestion_destination":
        months = _months(dates)
        region = next((p["name"] for p in places if p["kind"] == "region"), None)
        kb = destinations.suggest(prefs.get("tags", []), prefs.get("trip_types", []), months, region=region)
        if kb and (kb["in_tunisia"] or kb["abroad"]):
            wanted = {k: v for k, v in (("trip_types", prefs.get("trip_types")), ("wanted", prefs.get("tags")),
                                        ("months", sorted(months))) if v}
            return {**data, "user_preferences": wanted, **({"region": region} if region else {}),
                    "suggestions": kb, "source": "Wikivoyage + Open-Meteo", "kb": True}
        if months & {6, 7, 8}:
            themes, period = ["summer / beach", "nature / mountains"], "summer"
        elif months & {11, 12, 1, 2}:
            themes, period = ["winter / desert", "culture / history"], "winter"
        else:
            themes, period = list(SUGGESTIONS), None
        ideas = {t: SUGGESTIONS[t] for t in themes}
        ideas["abroad, no visa for Tunisians (check before booking)"] = \
            SUGGESTIONS["abroad, no visa for Tunisians (check before booking)"]
        return {**data, **SIM, **({"period": period} if period else {}), "ideas_by_theme": ideas}

    if sub == "cout_estime":
        if not city:
            return {**data, "missing": ["destination"]}
        budget = DAILY_BUDGET_TND.get(country)
        if not budget:
            return {**data, "place": city, "no_data": "no cost estimate for this country"}
        out = {**data, **SIM, "place": city, "daily_budget_tnd_per_person": budget,
               "excludes": "transport to the destination"}
        n = _nights(dates)
        if n:
            out["days"] = n
            out["total_tnd_per_person"] = {k: v * n for k, v in budget.items()}
        flight = FLIGHTS.get(("Tunis", city))
        if flight:
            out["cheapest_round_trip_flight_tnd"] = min(f["round_trip_from_tnd"] for f in flight)
        return out

    if sub == "paiement_budget":
        return {**data, **SIM, **PAYMENT}

    if sub == "formalites_visa":
        return {**data, "no_data": "no live source for visa requirements",
                "where_to_check": "the official website of the embassy or consulate of the destination country"}

    return {**data, "no_data": "unknown intent"}
