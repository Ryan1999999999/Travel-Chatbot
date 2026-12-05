"""Module 5 - benchmark of LLMs for answer generation: same 15 queries, same DATA, several models.

Fixed DATA (not live APIs) so every model sees exactly the same facts and invented numbers can be detected.
Queries come mostly from the real form answers. Automatic checks per answer:
    numbers_ok   every number in the answer exists in DATA or the question (1 % / 0.05 tolerance for rounding)
    script_ok    Latin letters for fr/en/tn_lat, Arabic letters for msa/tn_ar
    latency_s    wall time of the API call
Human checks (columns to fill in reports/llm_benchmark.csv): sounds_right (1-5: right language/dialect,
natural), correct (0/1: answers the question with the DATA, asks for what is missing, no extra fact).

Usage:
    python scripts/llm_benchmark.py
    python scripts/llm_benchmark.py --models groq:qwen/qwen3.8-27b gemini:gemini-flash-latest
"""
import argparse
import csv
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.llm import answer, load_env  # noqa: E402

DEFAULT_MODELS = [            # allam-2-7b dropped after v1: answers arabizi questions in Arabic script
    "gemini:gemini-flash-lite-latest",
    "nvidia:mistralai/mistral-large-4-1t-a52b",
    "groq:qwen/qwen3.8-27b",
    "groq:openai/gpt-oss-120b",
]
PAUSE_S = {"gemini": 6.0, "nvidia": 2.0, "groq": 2.5}   # stay under free-tier requests per minute

SIM = {"simulated": True}
CASES = [
    ("tn_lat", "kifech el jaw ghodwa f soussa?",
     {"intent": "meteo_prevision", "place": "Sousse", "date": "2026-12-06",
      "forecast": {"sky": "overcast", "min_c": 11, "max_c": 17, "rain_prob_pct": 3}}),
    ("tn_lat", "9adech el euro b dinar tawa?",
     {"intent": "taux_change", "base": "EUR", "target": "TND", "rate": 3.3486, "updated": "2026-12-05"}),
    ("tn_lat", "Fema taxi mel matar ? W b9adech",
     {"intent": "voiture_taxi", **SIM, "route": "Tunis-Carthage airport -> Tunis centre",
      "taxi_price_tnd": "15-20", "duration_min": 20}),
    ("tn_lat", "Chnwa ahsen wa9t bch nemchy l djerba ?",
     {"intent": "meilleure_periode", "place": "Djerba", "monthly_climate_2025": {
         "April": "15-24 C, 12 mm rain", "May": "18-28 C, 17 mm", "June": "21-33 C, 0 mm",
         "July": "25-36 C, 0 mm", "September": "23-32 C, 12 mm", "October": "19-29 C, 13 mm"}}),
    ("tn_lat", "9adeh lila fi hotel ?",
     {"intent": "prix_disponibilite", "missing": ["place", "dates"]}),
    ("tn_lat", "Famma vol direct men Tunis l Paris ? W 9adech soum billet?",
     {"intent": "vols", **SIM, "route": "Tunis -> Paris", "flights": [
         {"airline": "Tunisair", "direct": True, "duration": "2h20", "round_trip_from_tnd": 690},
         {"airline": "Transavia", "direct": True, "duration": "2h25", "round_trip_from_tnd": 540}]}),
    ("tn_lat", "Chnowa lawrak lezma lel visa Schengen?",
     {"intent": "formalites_visa", "no_data": "no live source for visa requirements",
      "where_to_check": "the official website of the embassy or consulate of the destination country"}),
    ("tn_lat", "Kadeh lezmni flouss l nharin f torkya",
     {"intent": "cout_estime", "place": "Turkey", "duration_days": 2, "no_data": "no cost estimate available"}),
    ("tn_ar", "قداش الحرارة في توزر غدوة؟",
     {"intent": "meteo_prevision", "place": "Tozeur", "date": "2026-12-06",
      "forecast": {"sky": "clear sky", "min_c": 9, "max_c": 20, "rain_prob_pct": 0}}),
    ("tn_ar", "نحب بيت في وتيل في الحمامات نهار السبت، قداش؟",
     {"intent": "prix_disponibilite", **SIM, "place": "Hammamet", "date": "2026-12-12", "room": "double",
      "hotels": [{"name": "Hotel Yasmine", "price_tnd_per_night": 180},
                 {"name": "Hotel Bel Azur", "price_tnd_per_night": 240},
                 {"name": "Residence Nour", "price_tnd_per_night": 95}]}),
    ("msa", "ما هو سعر صرف الدولار مقابل الدينار؟",
     {"intent": "taux_change", "base": "USD", "target": "TND", "rate": 3.0975, "updated": "2026-12-05"}),
    ("fr", "Quel temps fera-t-il à Tabarka ce week-end ?",
     {"intent": "meteo_prevision", "place": "Tabarka", "forecast": [
         {"date": "2026-12-05", "sky": "light rain", "min_c": 10, "max_c": 15, "rain_prob_pct": 60},
         {"date": "2026-12-06", "sky": "partly cloudy", "min_c": 9, "max_c": 16, "rain_prob_pct": 20}]}),
    ("fr", "Combien coûte une nuit à Djerba en août ?",
     {"intent": "prix_disponibilite", **SIM, "place": "Djerba", "month": "August",
      "price_from_tnd_per_night": 210, "board": "half board", "room": "double"}),
    ("en", "Is breakfast included at the hotel in Monastir?",
     {"intent": "services_equipements", **SIM, "place": "Monastir", "hotel": "Hotel Rivage",
      "breakfast": "included in half board and full board, not in room-only"}),
    ("en", "play some jazz music",
     {"intent": None, "out_of_scope": True}),
]


def numbers(text: str) -> list[float]:
    text = text.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789"))
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)                       # 3,35 -> 3.35
    # standalone numbers only: digits inside Arabizi words (m3ajjej, 9adech, a7sen) are letters, not numbers
    letter = r"A-Za-z\u00C0-\u024F\u0600-\u06FF"
    return [float(n) for n in re.findall(rf"(?<![{letter}\d.])\d+(?:\.\d+)?(?![{letter}\d])", text)]


def numbers_ok(answer_text: str, allowed_text: str) -> tuple[bool, list]:
    allowed = numbers(allowed_text)
    bad = [x for x in numbers(answer_text)
           if not any(abs(x - a) <= max(0.01 * abs(a), 0.051) for a in allowed)]
    return not bad, bad


def script_ok(text: str, lang: str) -> bool:
    ar, lat = len(re.findall(r"[؀-ۿ]", text)), len(re.findall(r"[A-Za-z]", text))
    if not ar + lat:
        return False
    share_ar = ar / (ar + lat)
    return share_ar >= 0.8 if lang in ("msa", "tn_ar") else share_ar <= 0.2


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="provider:model")
    ap.add_argument("--prompt", choices=["v1", "v2"], default="v2")
    ap.add_argument("--out", type=Path, default=None, help="default: reports/llm_benchmark_<prompt>.csv")
    args = ap.parse_args()
    args.out = args.out or Path(f"reports/llm_benchmark_{args.prompt}.csv")
    env = load_env()

    rows = []
    for spec in args.models:
        provider, model = spec.split(":", 1)
        print(f"\n===== {provider} / {model} =====")
        for i, (lang, query, data) in enumerate(CASES, 1):
            r = answer(query, lang, data, provider, model, env=env, prompt=args.prompt)
            ok_num, bad = numbers_ok(r["text"], query + " " + str(data))
            row = {"prompt": args.prompt, "model": f"{provider}:{model}", "model_version": r["model_version"], "case": i, "lang": lang,
                   "query": query, "answer": r["text"], "error": r["error"], "latency_s": r["latency_s"],
                   "numbers_ok": int(ok_num) if r["text"] else "", "invented_numbers": " ".join(map(str, bad)),
                   "script_ok": int(script_ok(r["text"], lang)) if r["text"] else "",
                   "sounds_right_1to5": "", "correct_0or1": ""}
            rows.append(row)
            status = r["error"][:80] if r["error"] else r["text"][:90].replace("\n", " ")
            print(f"  {i:2d} [{lang:6}] {r['latency_s']:5.1f}s  {status}")
            time.sleep(PAUSE_S.get(provider, 2.0))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\n===== SUMMARY (automatic checks, prompt {args.prompt}) =====")
    print(f"{'model':48} {'answered':>8} {'numbers ok':>10} {'script ok':>9} {'median s':>8}")
    for spec in args.models:
        rs = [r for r in rows if r["model"] == spec]
        done = [r for r in rs if not r["error"]]
        lat = sorted(r["latency_s"] for r in done)
        med = lat[len(lat) // 2] if lat else float("nan")
        print(f"{spec:48} {len(done):>5}/{len(rs)} {sum(r['numbers_ok'] == 1 for r in done):>7}/{len(done)} "
              f"{sum(r['script_ok'] == 1 for r in done):>6}/{len(done)} {med:>8.2f}")
    print(f"\nAll answers in {args.out} -> fill 'sounds_right_1to5' and 'correct_0or1' by hand.")


if __name__ == "__main__":
    main()
