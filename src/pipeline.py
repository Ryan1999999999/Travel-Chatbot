"""The chatbot: modules 1 -> 5 chained for one user message, with a small dialogue state.

    from src.pipeline import Pipeline
    bot = Pipeline()
    result, state = bot.run("9adech lila f hotel f soussa?")
    result, state = bot.run("w f djerba?", state)        # follow-up: the intent is kept, the place changes

Steps
    1  language            models/langid.joblib
    2  travel filter       models/filter_final.joblib (MiniLM + logreg). Score >= t_high -> travel. Otherwise
                           the LLM judge decides (cascade, src.llm.judge_travel); if the LLM is unavailable,
                           the binary threshold decides. Not travel -> fixed polite message, no LLM call.
    3  places + dates      module 4 (src.places, src.dates) + preferences (src.trip: honeymoon, family, beach,
                           calm..., food topic). Food question -> activites_visites; best period / climate with no
                           place but a period or preferences -> suggestion_destination.
    4  subcategory         models/category.joblib (tfidf, places/dates masked). If its confidence is below tau
                           (models/category_cascade.json, chosen with scripts/llm_category_cascade.py), the
                           LLM picks the intent (cascade, src.llm.judge_category); no file -> classifier only.
    5  data                live APIs (weather, climate, exchange rates) or the simulated agency catalogue
       answer              LLM (main provider, then fallback provider) writes the answer from DATA only
Dialogue state: the last places, dates, preferences and subcategory. A message without a place reuses the previous one; a very
short message with a place or a date but no clear intent ("w f djerba?") keeps the previous intent.

Try it (from the project root):
    python -m src.pipeline "kifech ta9s ghodwa f djerba?"
    python -m src.pipeline "9adech el euro b dinar?" --no-llm      # modules only, no API key needed
"""
import json
import re
import time
from datetime import date
from pathlib import Path

import joblib
import numpy as np

from src import apis, catalog, destinations
from src.dates import extract_dates
from src.llm import REWRITE_LATIN, mixed_script
from src.llm import answer as llm_answer
from src.llm import judge_category, judge_travel, load_env
from src.places import find_places, normalize
from src.textprep import preprocess
from src.trip import extract_preferences

# a weather word in the message: the question is about the weather, whatever the classifier hesitated on
WEATHER_WORDS = re.compile(r"(?<!\w)(?:ta9+e?s+|ta9is|tak+s|taks|t9es|jaw|jew|meteo|weather|forecast|temperature|"
                           r"s5ana|skhana|brd|bard|طقس|الطقس|الجو|سخانه|درجه الحراره)(?!\w)")
# a "when" word: "best period" questions; without one, "honeymoon in Paris" is about what to do there
WHEN_WORDS = re.compile(r"(?<!\w)(?:wa9t|wakt|waqt|wa9teh|wakteh|wa9tech|waktech|wa9tach|quand|when|periode|saison|"
                        r"season|mois|month|chhar|امتى|وقتاش|وقت|موسم|فصل)(?!\w)")
# a "where" word: with preferences and no precise place, the user wants destination ideas
WHERE_WORDS = re.compile(r"(?<!\w)(?:win|wen|wine|fin|fein|ou|where|anywhere|وين|فين|اين|أين)(?!\w)")
# last resort when an arabizi answer still holds Arabic words after the rewrite
ARABIC_TO_LATIN = {"نجوم": "njoum", "نجمة": "najma", "ليلة": "lila", "الليلة": "el lila", "دينار": "dinar",
                   "فندق": "hotel", "غرفة": "chambre", "يوم": "nhar", "درجة": "daraja"}


def latinize(text: str) -> str:
    for ar, lat in ARABIC_TO_LATIN.items():
        text = text.replace(ar, lat)
    text = re.sub(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]+", "", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


NEEDS_PLACE = {"meteo_prevision", "climat_general", "meilleure_periode", "recherche_hotel", "prix_disponibilite",
               "services_equipements", "activites_visites", "cout_estime", "vols", "train_bus_louage"}
USES_DATES = {"meteo_prevision", "climat_general", "prix_disponibilite", "cout_estime", "vols",
              "suggestion_destination"}
MONTHS_EN = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
             "November", "December"]

CANNED = {
    "out_of_scope": {
        "fr": "Je suis l'assistant de l'agence de voyage : je peux vous aider pour les transports, l'hébergement, "
              "la météo, le budget et les destinations. Quelle est votre question de voyage ?",
        "en": "I'm the travel agency assistant: I can help with transport, accommodation, weather, budget and "
              "destinations. What is your travel question?",
        "msa": "أنا مساعد وكالة الأسفار: يمكنني مساعدتك في النقل والإقامة والطقس والميزانية والوجهات. ما هو سؤالك حول السفر؟",
        "tn_ar": "أنا المساعد متاع وكالة الأسفار: نجّم نعاونك في النقل، الأوتيلات، الطقس، الميزانية والبلايص. شنوّة سؤالك على السفر؟",
        "tn_lat": "Ana l'assistant mta3 l'agence de voyage: najjem n3awnek fel transport, l'hotel, ta9s, el budget "
                  "w les destinations. Chnowa so2alek 3al safra?",
    },
    "error": {
        "fr": "Désolé, je n'arrive pas à répondre pour le moment. Pouvez-vous réessayer dans un instant ?",
        "en": "Sorry, I can't answer right now. Could you try again in a moment?",
        "msa": "عذرًا، لا أستطيع الإجابة الآن. هل يمكنك المحاولة بعد قليل؟",
        "tn_ar": "سامحني، ما نجّمش نجاوب توّا. عاود جرّب بعد شويّة.",
        "tn_lat": "Smahni, ma najjemch njewbek tawa. 3awed jareb ba3d chwaya.",
    },
}


class Pipeline:
    def __init__(self, models_dir: Path = Path("models"), provider: str = "groq",
                 model: str = "openai/gpt-oss-120b", fallback=("gemini", "gemini-flash-lite-latest"),
                 use_judge: bool = True, use_llm: bool = True, env: dict | None = None):
        self.langid = joblib.load(models_dir / "langid.joblib")["pipe"]
        cat = joblib.load(models_dir / "category.joblib")
        self.cat, self.mask, self.taxonomy = cat["pipe"], cat["mask"], cat["taxonomy"]
        self.cat_of = {s: c for c, subs in self.taxonomy.items() for s in subs}
        self.flt = joblib.load(models_dir / "filter_final.joblib")
        casc = models_dir / "category_cascade.json"
        cfg = json.loads(casc.read_text(encoding="utf-8")) if casc.exists() else {"tau": 0.0}
        self.cat_tau = cfg["tau"]
        self.cat_llm = (cfg.get("provider", provider), cfg.get("model", model))   # the LLM that was evaluated
        self.cat_prompt = cfg.get("prompt", "v1")                                  # and its prompt version
        from sentence_transformers import SentenceTransformer
        self.encoder = SentenceTransformer(self.flt["encoder"], device="cpu")
        self.provider, self.model, self.fallback = provider, model, fallback
        self.use_judge, self.use_llm = use_judge, use_llm
        self.env = env if env is not None else load_env()

    # ------------------------------------------------------------ module 2
    def _filter(self, text: str, cue: str = "") -> dict:
        """cue: a sure travel signal found by module 4 (trip type such as honeymoon, or a place AND a date)."""
        emb = self.encoder.encode([text], normalize_embeddings=True, show_progress_bar=False)
        score = float(self.flt["clf"].predict_proba(emb)[0, 1])
        if score >= self.flt["t_high"]:
            return {"score": score, "is_travel": True, "decided_by": "classifier (confident)"}
        if cue:
            return {"score": score, "is_travel": True, "decided_by": f"travel cue ({cue})"}
        if self.use_judge and self.use_llm:
            j = judge_travel(text, self.provider, self.model, self.env)
            if j["label"] is not None:
                return {"score": score, "is_travel": bool(j["label"]), "decided_by": "LLM judge",
                        "judge_latency_s": j["latency_s"]}
        # LLM unavailable: lenient threshold rather than rejecting real travellers
        low = self.flt.get("t_low", self.flt["threshold"])
        return {"score": score, "is_travel": score >= low, "decided_by": "classifier (LLM unavailable)"}

    # ------------------------------------------------------------ module 5, data
    @staticmethod
    def _amount_and_currencies(text: str):
        codes, amount = [], None
        for tok in normalize(text).split() + [w for w in re.findall(r"[€$£]", text)]:
            m = re.fullmatch(r"(\d+(?:[.,]\d+)?)([a-z€$£]*)", tok)
            if m and (not m.group(2) or apis.resolve_currency(m.group(2))):
                amount = amount or float(m.group(1).replace(",", "."))
                tok = m.group(2)
            code = apis.resolve_currency(tok) if tok else None
            if code and code not in codes:
                codes.append(code)
        return amount, codes

    def _weather(self, place: dict, dates: list[dict]) -> dict:
        kw = {"country_code": place["country"], "coords": place["coords"]}
        wanted = [d for d in dates if d.get("start")]
        if not wanted:
            w = apis.get_weather(place["geocode_name"], days=3, **kw)
            return {**self._place_info(place), "now": w["now"], "forecast": w["forecast"]}
        # several dates ("14 decembre ... 19 decembre"): cover the whole span
        start = min(d["start"] for d in wanted)
        end = max(d.get("end") or d["start"] for d in wanted)
        horizon = (date.fromisoformat(start) - date.today()).days
        if horizon <= 15:
            w = apis.get_weather(place["geocode_name"], days=16, **kw)
            days = [f for f in w["forecast"] if start <= f["date"] <= end][:7]
            return {**self._place_info(place), "requested": f"{start} -> {end}", "forecast": days}
        c = self._climate(place, dates)
        return {**c, "note": "date beyond the 16-day forecast: typical climate of that month instead"}

    @staticmethod
    def _place_info(place: dict) -> dict:
        info = {"place": place["name"]}
        if place["kind"] == "country" or place["geocode_name"] != place["name"]:
            info["weather_measured_in"] = place["geocode_name"]   # e.g. Turkey -> Istanbul, Djerba -> Houmt Souk
        return info

    def _climate(self, place: dict, dates: list[dict]) -> dict:
        c = apis.get_climate(place["geocode_name"], country_code=place["country"], coords=place["coords"])
        months = [{"month": MONTHS_EN[m["month"] - 1], "min_c": m["avg_min_c"], "max_c": m["avg_max_c"],
                   "rain_mm": m["rain_mm"]} for m in c["months"]]
        wanted = set()
        for d in dates:
            if d.get("start"):
                m, last = int(d["start"][5:7]), int((d.get("end") or d["start"])[5:7])
                while True:                     # every month of the period (summer = June, July, August)
                    wanted.add(m)
                    if m == last or len(wanted) == 12:
                        break
                    m = m % 12 + 1
        if wanted:
            months = [m for m in months if MONTHS_EN.index(m["month"]) + 1 in wanted] or months
        return {**self._place_info(place), f"monthly_climate_{c['reference_year']}": months}

    def _data(self, sub: str, query: str, places: list[dict], dates: list[dict],
              prefs: dict | None = None) -> tuple[dict, list[str]]:
        """DATA for the LLM + list of live sources used (for the attribution lines)."""
        base = {"intent": sub}
        place = places[-1] if places else None
        try:
            if sub in ("meteo_prevision", "climat_general", "meilleure_periode"):
                if not place:
                    return {**base, "missing": ["place"]}, []
                if place["kind"] == "region":
                    return {**base, "place": place["name"], "missing": ["a city in this region"]}, []
                fn = self._weather if sub == "meteo_prevision" else self._climate
                return {**base, **fn(place, dates if sub != "meilleure_periode" else [])}, ["weather"]
            if sub == "taux_change":
                amount, codes = self._amount_and_currencies(query)
                if not codes:
                    codes = ["EUR"]
                base_c = codes[0]
                target = codes[1] if len(codes) > 1 else ("TND" if base_c != "TND" else "EUR")
                r = apis.convert(amount, base_c, target) if amount else apis.get_rate(base_c, target)
                return {**base, **r, "inverse": f"1 {target} = {1 / r['rate']:.4f} {base_c}"}, ["currency"]
        except apis.ApiError as e:
            return {**base, "no_data": f"live service unavailable right now ({str(e)[:80]})"}, []
        return catalog.lookup(sub, places, dates, prefs), []

    # ------------------------------------------------------------ main entry
    def run(self, query: str, state: dict | None = None) -> tuple[dict, dict]:
        state = dict(state or {})
        t = {}
        t0 = time.perf_counter()
        lang = str(self.langid.predict([query])[0])
        t["langid_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        places, dates = find_places(query), extract_dates(query)
        prefs = extract_preferences(query)                  # trip type, kind of place, food topic
        t["entities_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        cue = ("trip type: " + ", ".join(prefs["trip_types"]) if prefs["trip_types"]
               else "place + date" if places and any(d.get("start") for d in dates) else "")
        travel = self._filter(query, cue)
        t["filter_ms"] = (time.perf_counter() - t0) * 1000
        result = {"query": query, "lang": lang, "travel": travel, "timings_ms": t}
        if not travel["is_travel"]:
            return {**result, "answer": CANNED["out_of_scope"][lang], "answered_by": "fixed message"}, state

        if not (prefs["trip_types"] or prefs["tags"]) and state.get("prefs"):
            prefs = {**prefs, "trip_types": state["prefs"]["trip_types"], "tags": state["prefs"]["tags"]}
        t0 = time.perf_counter()
        proba = self.cat.predict_proba([preprocess(query, self.mask)])[0]
        best = int(np.argmax(proba))
        sub, conf = str(self.cat.classes_[best]), float(proba[best])
        t["category_ms"] = (time.perf_counter() - t0) * 1000

        # dialogue state: short follow-up with an entity but an unclear intent keeps the previous intent
        context = []
        cat_by = "classifier"
        if state.get("subcategory") and len(normalize(query).split()) <= 4 and (places or dates) and conf < 0.5:
            sub, context, cat_by = state["subcategory"], ["intent from previous message"], "previous message"
        elif conf < self.cat_tau and self.use_llm:
            t1 = time.perf_counter()
            j = judge_category(query, *self.cat_llm, self.env, prompt=self.cat_prompt)
            t["category_llm_ms"] = (time.perf_counter() - t1) * 1000
            if j["label"]:
                sub, cat_by = j["label"], "LLM (classifier unsure)"

        # rules on THIS message's entities (before the dialogue state fills the gaps)
        norm = normalize(query)
        if WEATHER_WORDS.search(norm) and self.cat_of[sub] != "meteo_saison":
            sub, context = "meteo_prevision", context + ["weather word -> weather"]
        only_regions = not places or all(p["kind"] == "region" for p in places)
        if (cat_by != "previous message" and sub != "suggestion_destination" and only_regions
                and (prefs["trip_types"] or prefs["tags"]) and WHERE_WORDS.search(norm)):
            sub, context = "suggestion_destination", context + ["'where' + preferences -> destination ideas"]
        if (prefs["trip_types"] and places and sub in ("meilleure_periode", "climat_general")
                and not WEATHER_WORDS.search(norm) and not WHEN_WORDS.search(norm)):
            sub, context = "activites_visites", context + ["trip type + place, no 'when' -> what to do there"]
        if prefs["food"] and sub != "activites_visites":
            sub, context = "activites_visites", context + ["food question -> activities & dishes"]
        # "best period / climate" needs a place by definition; with no place but a period or preferences
        # ("la meilleure destination pour l'été", "a calm place for a honeymoon"), the only sensible reading is:
        # which destination?
        if (cat_by != "previous message" and sub in ("meilleure_periode", "climat_general") and not places
                and (any(d.get("start") for d in dates) or prefs["tags"] or prefs["trip_types"])):
            sub, context = "suggestion_destination", context + ["no place + a period/preferences -> suggestion"]

        if not places and state.get("places") and sub in NEEDS_PLACE:
            places, context = state["places"], context + ["place from previous message"]
        if not dates and state.get("dates") and sub in USES_DATES:
            dates, context = state["dates"], context + ["dates from previous message"]

        t0 = time.perf_counter()
        data, sources = self._data(sub, query, places, dates, prefs)
        if data.pop("kb", False):
            sources.append("wikivoyage")
        t["data_ms"] = (time.perf_counter() - t0) * 1000
        result.update({"places": places, "dates": dates, "subcategory": sub, "category": self.cat_of[sub],
                       "category_confidence": round(conf, 3), "category_decided_by": cat_by, "context_used": context, "data": data,
                       "preferences": {k: v for k, v in prefs.items() if v and k != "surfaces"},
                       "attribution": [a for a, s in zip(apis.ATTRIBUTION + [destinations.CREDIT],
                                                         ("weather", "currency", "wikivoyage")) if s in sources],
                       "simulated": bool(data.get("simulated"))})
        new_state = {"places": places or state.get("places"), "dates": dates or state.get("dates"),
                     "subcategory": sub, "prefs": prefs}

        if not self.use_llm:
            return {**result, "answer": None, "answered_by": "no LLM (dry run)"}, new_state
        t0 = time.perf_counter()
        llm = {}
        for provider, model in ((self.provider, self.model), self.fallback):
            llm = llm_answer(query, lang, data, provider, model, env=self.env)
            llm["provider"], llm["model_called"] = provider, model
            if not llm["error"] and llm["text"]:
                break
        if llm.get("text") and mixed_script(llm["text"], lang):
            # Arabic letters inside a Latin-script answer: ask once for a rewrite, keep it only if it is clean
            again = llm_answer(query, lang, data, llm["provider"], llm["model_called"], env=self.env,
                               extra_instruction=REWRITE_LATIN)
            fixed = bool(again.get("text")) and not again.get("error") and not mixed_script(again["text"], lang)
            if fixed:
                again["provider"], again["model_called"] = llm["provider"], llm["model_called"]
                llm = again
            if not fixed:                   # last resort: transliterate a few words, drop leftover Arabic letters
                llm["text"] = latinize(llm["text"])
            llm["script_rewrite"] = "fixed" if fixed else "latinized"
        t["answer_ms"] = (time.perf_counter() - t0) * 1000
        if llm.get("error") or not llm.get("text"):
            return {**result, "answer": CANNED["error"][lang], "answered_by": "fixed message (LLM error)",
                    "llm": llm}, new_state
        return {**result, "answer": llm["text"], "answered_by": f"{llm['provider']}:{llm['model_version']}",
                "llm": llm}, new_state


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("query", nargs="+")
    ap.add_argument("--no-llm", action="store_true", help="run modules 1-5 data only (no LLM call)")
    args = ap.parse_args()
    bot = Pipeline(use_llm=not args.no_llm)
    res, _ = bot.run(" ".join(args.query))
    print(json.dumps(res, ensure_ascii=False, indent=2, default=str))
