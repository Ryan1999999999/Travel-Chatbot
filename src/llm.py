"""Module 5 - answer generation with an LLM, in the user's language, from the data our modules collected.

The LLM does NOT understand the request (modules 1-4 did) and must NOT add facts: it rewrites the structured
data into one short answer. Three providers, same interface:
    gemini  Google AI Studio (generateContent API)
    nvidia  build.nvidia.com (OpenAI-compatible)
    groq    console.groq.com (OpenAI-compatible)
Keys come from .env (GEMINI_API_KEY, NVIDIA_API_KEY, GROQ_API_KEY), never from the code.

    from src.llm import answer
    r = answer("kifech el jaw ghodwa f soussa?", "tn_lat", {"intent": "meteo_prevision", ...},
               provider="gemini", model="gemini-flash-latest")
    r["text"], r["latency_s"], r["model_version"], r["error"]
"""
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

LANG_INSTRUCTIONS = {
    "tn_lat": "Tunisian Arabic (Derja) written in Latin letters with digits for some sounds (3, 7, 9, 5), exactly "
              "as Tunisians text each other (arabizi), French words are fine. NOT Modern Standard Arabic, NOT Moroccan, "
              "NOT Egyptian, NOT Arabic script.",
    "tn_ar": "Tunisian Arabic (Derja) written in Arabic script, as Tunisians speak it. NOT Modern Standard Arabic.",
    "msa": "Modern Standard Arabic (fusha), in Arabic script.",
    "fr": "French.",
    "en": "English.",
}

SYSTEM_PROMPT = """You are the assistant of a Tunisian travel agency. You receive the user's question and DATA collected \
by our system (APIs or simulated agency offers). Write the answer.

Rules:
1. Language: answer ONLY in {language}
2. Use ONLY the facts in DATA. Never invent a price, a temperature, a time, a flight, a hotel or a rule. \
Keep numbers exactly as given (you may round to 1 decimal).
3. If DATA says information is missing ("missing" field), ask ONE short question to get it. \
If DATA has no relevant fact ("no_data"), say you don't have this information and, if DATA gives one, where to check.
4. If DATA says the question is out of scope, say politely that you only help with travel.
5. Simulated offers ("simulated": true) are agency offers: present them normally.
6. Be brief: 1 to 3 sentences, friendly, no lists, no markdown."""

# v2: fixes observed in benchmark v1 (Moroccan words, currency changed, alphabet switched mid-answer).
LANG_INSTRUCTIONS_V2 = {
    **LANG_INSTRUCTIONS,
    "tn_lat": LANG_INSTRUCTIONS["tn_lat"] + " Use Tunisian words such as bech, famma, ma fammech, t7eb, behi, "
              "barcha, chnowa, tawa, ghodwa, 9addech. NEVER use Moroccan or Egyptian words such as ghadi, kayn, "
              "bghiti, wakha, daba, 3ayez, dilwa9ti. Example of the expected style: "
              "\"Ghodwa f Sousse el jaw bech ykoun m3ajjej, el 7rara bin 11 w 17 daraja, w ma fammech chta.\"",
    "tn_ar": LANG_INSTRUCTIONS["tn_ar"] + " Use Tunisian words such as باش، فمّا، ما فمّاش، تحب، برشا، شنوّة، "
             "توّا، غدوة، قدّاش. NEVER use Moroccan or Egyptian words such as غادي، كاين، بغيت، عايز، دلوقتي. "
             "Example: \"غدوة في سوسة الطقس باش يكون مغيّم، السخانة بين 11 و17 درجة.\"",
}

SYSTEM_PROMPT_V2 = SYSTEM_PROMPT + """
7. Keep currencies and units exactly as in DATA: TND stays TND (or "dinar"), never € or $ unless DATA says so; \
°C stays °C, never below zero unless DATA says so.
8. Write the whole answer in ONE alphabet: Latin letters for arabizi, Arabic letters for Arabic. Never switch mid-answer."""

# v3: clearer answers (direct first sentence, one line per item, one follow-up question). Rule 6 replaced.
RULE6_V2 = "6. Be brief: 1 to 3 sentences, friendly, no lists, no markdown."
RULE6_V3 = """6. Make the answer clear and easy to read:
- Start with ONE short sentence that answers the question directly.
- If DATA has several items (hotels, flights, destinations, days, activities, dishes), put each one on its own \
line starting with "• ", at most 4 lines, each with its key facts (name, price, time, temperature).
- If something is missing or useful, end with ONE short question (dates, budget, city...).
- Plain text only: no markdown, no **, no #, no tables. About 80 words at most."""
assert RULE6_V2 in SYSTEM_PROMPT_V2
SYSTEM_PROMPT_V3 = SYSTEM_PROMPT_V2.replace(RULE6_V2, RULE6_V3)

PROMPTS = {"v1": (SYSTEM_PROMPT, LANG_INSTRUCTIONS), "v2": (SYSTEM_PROMPT_V2, LANG_INSTRUCTIONS_V2),
           "v3": (SYSTEM_PROMPT_V3, LANG_INSTRUCTIONS_V2)}

ENDPOINTS = {
    "groq": "https://api.groq.com/openai/v1/chat/completions",
    "nvidia": "https://integrate.api.nvidia.com/v1/chat/completions",
}
KEY_VARS = {"gemini": "GEMINI_API_KEY", "nvidia": "NVIDIA_API_KEY", "groq": "GROQ_API_KEY"}
TIMEOUT_S = 60


def load_env(path: Path = Path(".env")) -> dict:
    env = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def _post(url: str, headers: dict, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "travel-chatbot-student-project", **headers})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8"))


def _clean(text: str) -> str:
    """Remove hidden reasoning blocks some open models print, and markdown emphasis."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]", "", text)     # stray control characters (seen: \u0007)
    return text.replace("**", "").strip()


def _call_openai_compatible(provider, model, key, system, user, max_tokens, temperature=0.3):
    body = {"model": model, "temperature": temperature, "max_tokens": max_tokens,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    extras = []
    if "gpt-oss" in model:
        extras.append({"reasoning_effort": "low"})       # reasoning models: think as little as possible
    if "qwen3" in model or "mistral-large" in model:
        extras.append({"reasoning_effort": "none"})
    for extra in extras + [{}]:                          # retry without the extra if the API refuses it
        try:
            data = _post(ENDPOINTS[provider], {"Authorization": f"Bearer {key}"}, {**body, **extra})
        except urllib.error.HTTPError as e:
            if e.code == 400 and extra:
                continue
            raise
        choice = data["choices"][0]
        text = _clean(choice["message"].get("content") or "")
        if not text and choice.get("finish_reason") == "length":
            # the model spent all its tokens on hidden reasoning: give it more room once
            data = _post(ENDPOINTS[provider], {"Authorization": f"Bearer {key}"},
                         {**body, **extra, "max_tokens": max_tokens * 4})
            choice = data["choices"][0]
            text = _clean(choice["message"].get("content") or "")
        if not text:
            raise RuntimeError(f"empty answer (finish_reason={choice.get('finish_reason')})")
        return text, data.get("model", model)


def _call_gemini(model, key, system, user, max_tokens, temperature=0.3):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}}
    for thinking in ({"thinkingConfig": {"thinkingBudget": 0}}, {}):   # no hidden reasoning when allowed
        try:
            b = {**body, "generationConfig": {**body["generationConfig"], **thinking}}
            data = _post(url, {"x-goog-api-key": key}, b)
            parts = data["candidates"][0]["content"].get("parts", [])
            return _clean("".join(p.get("text", "") for p in parts)), data.get("modelVersion", model)
        except urllib.error.HTTPError as e:
            if e.code == 400 and thinking:
                continue
            raise


ARABIC_LETTER = re.compile(r"[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]")
LATIN_SCRIPT_LANGS = {"fr", "en", "tn_lat"}
REWRITE_LATIN = ("Your previous answer mixed Arabic letters into a text that must be written in Latin letters. "
                 "Write the WHOLE answer again in Latin letters only (arabizi with digits 3, 7, 9, 5 for Tunisian), "
                 "no Arabic letter at all.")


def mixed_script(text: str, lang: str) -> bool:
    """True when an answer that must be in Latin letters contains Arabic letters (seen with gpt-oss on arabizi
    answers despite rule 8 of prompt v2). Arabic-script answers are not checked: TND, °C and numbers are Latin."""
    return lang in LATIN_SCRIPT_LANGS and bool(ARABIC_LETTER.search(text))


def answer(query: str, lang: str, data: dict, provider: str, model: str, max_tokens: int = 500,
           env: dict | None = None, prompt: str = "v3", extra_instruction: str = "") -> dict:
    """Generate the answer. Never raises: errors are returned in the result. prompt: "v1" or "v2".
    extra_instruction: appended to the system prompt (used for the one-time rewrite of a mixed-script answer)."""
    env = env if env is not None else load_env()
    key = env.get(KEY_VARS[provider], "")
    system_tpl, langs = PROMPTS[prompt]
    system = system_tpl.format(language=langs[lang]) + (f"\n{extra_instruction}" if extra_instruction else "")
    user = f"QUESTION: {query}\nDATA: {json.dumps(data, ensure_ascii=False)}"
    t0 = time.perf_counter()
    try:
        if not key:
            raise RuntimeError(f"{KEY_VARS[provider]} missing in .env")
        if provider == "gemini":
            text, version = _call_gemini(model, key, system, user, max_tokens)
            if not text:
                raise RuntimeError("empty answer")
        else:
            text, version = _call_openai_compatible(provider, model, key, system, user, max_tokens)
        return {"text": text, "latency_s": round(time.perf_counter() - t0, 2), "model_version": version, "error": ""}
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        return {"text": "", "latency_s": round(time.perf_counter() - t0, 2), "model_version": model,
                "error": f"HTTP {e.code}: {detail}"}
    except Exception as e:
        return {"text": "", "latency_s": round(time.perf_counter() - t0, 2), "model_version": model, "error": str(e)}


JUDGE_PROMPT = """You are the request filter of a Tunisian travel agency chatbot. The agency answers questions about:
transport (flights, airports, trains, buses, louage, taxis, car rental), accommodation (hotels, prices, availability,
services), weather (forecast, best season, climate), budget (exchange rates, trip cost, payment), destinations
(suggestions, activities, visits, visas and travel documents).
Messages can be in Tunisian Arabic written in Latin letters with digits (arabizi), Tunisian Arabic, Modern Standard
Arabic, French or English, often mixed and with spelling mistakes.
Reply with exactly one word: TRAVEL if the message is a question or request the agency could handle, OTHER otherwise
(small talk, other topics, insults, empty or meaningless text)."""

# v2: written AFTER the error analysis of v1 on the real test queries (two error types: weather / short
# follow-up questions refused; travel-flavoured comments and personal questions accepted). The rules are stated in
# general terms without test sentences, but v2 scores on that test set are optimistic: the fresh query set is the
# honest evaluation.
JUDGE_PROMPT_V2 = JUDGE_PROMPT.rsplit("Reply with", 1)[0] + """Rules:
- TRAVEL: a request for information or a service in that scope, even very short, without a place name, or about
  today's weather. The user may be in the middle of a conversation, so short follow-up questions about prices,
  routes, meals or rooms are requests too.
- OTHER: anything that is not a request to the agency, even if it mentions travel: opinions, complaints, stories,
  comments on a past trip, questions addressed to a friend about their own life, and requests about other topics
  (shopping, phones, car repairs, stocks, music, sport...).
Reply with exactly one word: TRAVEL or OTHER."""
JUDGE_PROMPTS = {"v1": JUDGE_PROMPT, "v2": JUDGE_PROMPT_V2}


def judge_travel(query: str, provider: str = "groq", model: str = "openai/gpt-oss-120b",
                 env: dict | None = None, prompt: str = "v2") -> dict:
    """LLM yes/no travel filter (used only when the module 2 classifier is unsure). Never raises.
    Returns {"label": 1 (travel) / 0 (other) / None (error or unclear), "raw", "latency_s", "error"}."""
    env = env if env is not None else load_env()
    key = env.get(KEY_VARS[provider], "")
    t0 = time.perf_counter()
    try:
        if not key:
            raise RuntimeError(f"{KEY_VARS[provider]} missing in .env")
        if provider == "gemini":
            raw, _ = _call_gemini(model, key, JUDGE_PROMPTS[prompt], f"MESSAGE: {query}", 200)
        else:
            raw, _ = _call_openai_compatible(provider, model, key, JUDGE_PROMPTS[prompt], f"MESSAGE: {query}", 200)
        word = re.sub(r"[^A-Z]", " ", raw.upper()).split()
        label = 1 if "TRAVEL" in word[:3] else 0 if "OTHER" in word[:3] else None
        return {"label": label, "raw": raw[:80], "latency_s": round(time.perf_counter() - t0, 2), "error": ""}
    except urllib.error.HTTPError as e:
        return {"label": None, "raw": "", "latency_s": round(time.perf_counter() - t0, 2),
                "error": f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"}
    except Exception as e:
        return {"label": None, "raw": "", "latency_s": round(time.perf_counter() - t0, 2), "error": str(e)}


CATEGORY_PROMPT = """You classify the messages sent to a Tunisian travel agency chatbot into exactly one intent.
Messages can be in Tunisian arabizi, Tunisian Arabic, Modern Standard Arabic, French or English, often mixed.
Intents:
vols                    flights, airports, flight times, check-in, luggage
train_bus_louage        trains, buses, louages, metro, getting from one city to another by land
voiture_taxi            taxis, car rental, transfers, driving
recherche_hotel         finding or recommending a hotel or accommodation
prix_disponibilite      price per night, availability, booking a room
services_equipements    what a hotel offers: pool, wifi, meals, board, view, parking
meteo_prevision         weather forecast for given days (today, tomorrow, next week)
meilleure_periode       best time / season / month to visit a given place
climat_general          usual climate of a place (temperatures, rain, humidity) without a precise date
taux_change             exchange rates, converting money, where to change money
cout_estime             how much a trip or a stay costs, budget needed
paiement_budget         how to pay, payment methods, instalments, deposits, cheap options for a small budget
suggestion_destination  where to go, recommending a destination or a kind of trip
activites_visites       what to do or visit in a place, excursions, sights
formalites_visa         visas, passports, documents, entry rules
Reply with the intent name only."""
# v2: written AFTER the error analysis of v1 on the test set (reports/llm_category_cascade.txt, "both wrong"):
# - cancelling / changing a booking had no intent -> prix_disponibilite (bookings); check-in time -> vols unless a
#   hotel is named; "can I swim in Djerba in November" is climate of a month, not the best period;
# - Tunisian words the model misread: "el kar / lcar / الكار" is a BUS (not a car), "nsarref / نصرّف" = change money,
#   "louage / لواج" = shared taxi between cities (train_bus_louage), "ta9s / الطقس" = weather.
# The rules are general, but they were chosen while looking at test errors: v2 scores on this test set are
# slightly optimistic (same caveat as JUDGE_PROMPT_V2). temperature = 0 for both versions from now on.
CATEGORY_PROMPT_V2 = CATEGORY_PROMPT.replace(
    "prix_disponibilite      price per night, availability, booking a room",
    "prix_disponibilite      price per night, availability, booking a room, cancelling or changing a booking, refunds"
).replace(
    "vols                    flights, airports, flight times, check-in, luggage",
    "vols                    flights, airports, flight times, check-in (unless a hotel is named), luggage"
).replace(
    "meilleure_periode       best time / season / month to visit a given place",
    "meilleure_periode       WHEN to go: best time / season / month to visit a given place"
).replace(
    "climat_general          usual climate of a place (temperatures, rain, humidity) without a precise date",
    "climat_general          WHAT the climate is usually like (temperatures, rain, swimming, cold nights), also for a "
    "given month or season"
).replace(
    "suggestion_destination  where to go, recommending a destination or a kind of trip",
    "suggestion_destination  WHERE to go: recommending a destination (country, city, region) or a kind of trip"
).replace(
    "activites_visites       what to do or visit in a place, excursions, sights",
    "activites_visites       WHAT to do or visit once the place is chosen, excursions, sights, what is around"
).replace("Reply with the intent name only.", """Tunisian words: "el kar", "lcar", "الكار", "الكيران" = bus (train_bus_louage, NOT a car); "louage", "لواج" = \
shared taxi between cities (train_bus_louage); "nsarref", "نصرّف" = change money (taux_change); "ta9s", "taks", \
"الطقس" = weather; "9addech", "kadeh", "قدّاش" = how much; "lila", "ليلة" = night (hotel).
Examples:
"وقتاش يخرج الكار لسوسة؟" -> train_bus_louage
"فمّا بيت فاضية في الأوتيل نهار السبت؟" -> prix_disponibilite
"nheb nbaddel el date mta3 el hotel" -> prix_disponibilite
"win nsarref el flous f djerba?" -> taux_change
"Il fait combien en moyenne à Tabarka en hiver ?" -> climat_general
Reply with the intent name only.""")
CATEGORY_PROMPTS = {"v1": CATEGORY_PROMPT, "v2": CATEGORY_PROMPT_V2}
CATEGORY_LABELS = ["vols", "train_bus_louage", "voiture_taxi", "recherche_hotel", "prix_disponibilite",
                   "services_equipements", "meteo_prevision", "meilleure_periode", "climat_general", "taux_change",
                   "cout_estime", "paiement_budget", "suggestion_destination", "activites_visites", "formalites_visa"]


def judge_category(query: str, provider: str = "groq", model: str = "openai/gpt-oss-120b",
                   env: dict | None = None, prompt: str = "v2", temperature: float = 0.0) -> dict:
    """LLM subcategory (module 3 fallback when the classifier is unsure). Never raises.
    Returns {"label": one of CATEGORY_LABELS or None, "raw", "latency_s", "error"}."""
    env = env if env is not None else load_env()
    key = env.get(KEY_VARS[provider], "")
    t0 = time.perf_counter()
    try:
        if not key:
            raise RuntimeError(f"{KEY_VARS[provider]} missing in .env")
        call = _call_gemini if provider == "gemini" else \
            (lambda m, k, s, u, n, t: _call_openai_compatible(provider, m, k, s, u, n, t))
        raw, _ = call(model, key, CATEGORY_PROMPTS[prompt], f"MESSAGE: {query}", 200, temperature)
        found = [l for l in CATEGORY_LABELS if re.search(rf"\b{l}\b", raw)]
        label = min(found, key=raw.index) if found else None      # first intent named in the reply
        return {"label": label, "raw": raw[:80], "latency_s": round(time.perf_counter() - t0, 2), "error": ""}
    except urllib.error.HTTPError as e:
        return {"label": None, "raw": "", "latency_s": round(time.perf_counter() - t0, 2),
                "error": f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"}
    except Exception as e:
        return {"label": None, "raw": "", "latency_s": round(time.perf_counter() - t0, 2), "error": str(e)}
