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

PROMPTS = {"v1": (SYSTEM_PROMPT, LANG_INSTRUCTIONS), "v2": (SYSTEM_PROMPT_V2, LANG_INSTRUCTIONS_V2)}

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
    return text.replace("**", "").strip()


def _call_openai_compatible(provider, model, key, system, user, max_tokens):
    body = {"model": model, "temperature": 0.3, "max_tokens": max_tokens,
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


def _call_gemini(model, key, system, user, max_tokens):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": max_tokens}}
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


def answer(query: str, lang: str, data: dict, provider: str, model: str, max_tokens: int = 300,
           env: dict | None = None, prompt: str = "v2") -> dict:
    """Generate the answer. Never raises: errors are returned in the result. prompt: "v1" or "v2"."""
    env = env if env is not None else load_env()
    key = env.get(KEY_VARS[provider], "")
    system_tpl, langs = PROMPTS[prompt]
    system = system_tpl.format(language=langs[lang])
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
