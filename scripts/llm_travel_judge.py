"""Module 2 cascade: the classifier decides when it is sure, the LLM decides when it is not.

Why: with real users the MiniLM filter cannot separate travel from non-travel well enough (travel_filter_real.py):
any threshold either refuses many real travel questions or lets many off-topic ones through, and its 3-zone rule
puts ~half of the real travel questions in the "unsure" zone. Instead of asking the user, the unsure zone is sent
to the LLM that module 5 already uses (src.llm.judge_travel: one word, TRAVEL or OTHER).

Data: reports/travel_filter_real_rows.csv (held-out scores of setting C + logreg, repeat 0): every real form
answer (travel + hors_voyage) and a seeded sample of the synthetic test rows. The LLM is called on all of them so
that three systems can be compared on the same queries:
    classifier   binary threshold (>= 90 % travel kept on calibration)
    LLM alone    every query goes to the LLM
    cascade      answer zone -> travel, refuse zone -> non-travel, unsure zone -> LLM
LLM answers are cached in reports/llm_travel_judge_cache.csv: an interrupted run resumes where it stopped.

Usage (from the project root, needs GROQ_API_KEY in .env):
    python scripts/llm_travel_judge.py
    python scripts/llm_travel_judge.py --provider gemini --model gemini-flash-lite-latest --sleep 4
Outputs: reports/llm_travel_judge_<prompt>.txt
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.llm import judge_travel, load_env  # noqa: E402


def rates(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    kept = 100 * (pred[y == 1] == 1).mean() if (y == 1).any() else np.nan
    rej = 100 * (pred[y == 0] == 0).mean() if (y == 0).any() else np.nan
    return kept, rej, int((y == 1).sum()), int((y == 0).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=Path, default=Path("reports/travel_filter_real_rows.csv"))
    ap.add_argument("--provider", default="groq", choices=["groq", "gemini", "nvidia"])
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--prompt", default="v2", choices=["v1", "v2"], help="judge prompt version (src/llm.py)")
    ap.add_argument("--n-synthetic", type=int, default=120, help="synthetic test rows sampled (half travel)")
    ap.add_argument("--sleep", type=float, default=2.2, help="seconds between calls (free-tier rate limits)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.rows, encoding="utf-8-sig", dtype={"text": str}, keep_default_na=False)
    df["y"], df["score"] = df["y"].astype(int), df["score"].astype(float)
    real = df[df["data"] == "real"]
    syn = df[df["data"] == "synthetic"]
    half = args.n_synthetic // 2
    syn = pd.concat([syn[syn.y == 1].sample(min(half, (syn.y == 1).sum()), random_state=args.seed),
                     syn[syn.y == 0].sample(min(half, (syn.y == 0).sum()), random_state=args.seed)])
    data = pd.concat([real, syn], ignore_index=True)

    cache_path = Path("reports/llm_travel_judge_cache.csv")
    cache = (pd.read_csv(cache_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
             if cache_path.exists() else pd.DataFrame(columns=["model", "text", "label", "raw", "latency_s"]))
    done = {(m, t): r for m, t, r in zip(cache["model"], cache["text"], cache.to_dict("records"))}
    env = load_env()
    key = f"{args.model}|{args.prompt}"
    # caches written before prompt versions existed hold v1 answers under the bare model name
    done = {((m if "|" in m else f"{m}|v1"), t): r for (m, t), r in done.items()}
    todo = [t for t in dict.fromkeys(data["text"]) if (key, t) not in done]
    print(f"{len(data)} queries ({len(real)} real, {len(syn)} synthetic) | {len(todo)} LLM calls to make "
          f"(~{len(todo) * (args.sleep + 1) / 60:.0f} min)")
    errors = 0
    for i, text in enumerate(todo, 1):
        r = judge_travel(text, args.provider, args.model, env, prompt=args.prompt)
        if r["error"]:
            errors += 1
            print(f"  error: {r['error'][:120]}")
            if "429" in r["error"]:
                time.sleep(30)
            if errors >= 10:
                print("too many errors, stopping (cached answers are kept, rerun to resume)")
                break
            continue
        rec = {"model": key, "text": text, "label": "" if r["label"] is None else str(r["label"]),
               "raw": r["raw"], "latency_s": str(r["latency_s"])}
        done[(key, text)] = rec
        pd.DataFrame(list(done.values())).to_csv(cache_path, index=False, encoding="utf-8-sig")
        if i % 20 == 0:
            print(f"  {i}/{len(todo)}")
        time.sleep(args.sleep)

    data["llm"] = [done.get((key, t), {}).get("label", "") for t in data["text"]]
    data["llm_s"] = [float(done.get((key, t), {}).get("latency_s", "nan") or "nan") for t in data["text"]]
    missing = (data["llm"] == "").sum()
    if missing:
        print(f"{missing} queries without a usable LLM answer: counted as TRAVEL (the safe default)")
    data["llm"] = data["llm"].replace("", "1").astype(int)
    data["clf"] = (data["score"] >= data["t_bin"]).astype(int)
    data["cascade"] = np.where(data["zone"] == "answer", 1, np.where(data["zone"] == "refuse", 0, data["llm"]))
    data["cascade_nr"] = np.where(data["zone"] == "answer", 1, data["llm"])   # no refuse zone: unsure + low -> LLM

    lines = [f"Module 2 cascade | LLM: {args.provider} {args.model} (judge prompt {args.prompt}) | classifier: MiniLM + logreg (setting C, "
             f"held-out scores, repeat 0)", ""]
    table = []
    for name, part in (("real users", data[data.data == "real"]), ("synthetic", data[data.data == "synthetic"])):
        for system in ("clf", "llm", "cascade", "cascade_nr"):
            kept, rej, n1, n0 = rates(part["y"], part[system])
            table.append({"data": name, "system": {"clf": "classifier (binary)", "llm": "LLM alone",
                                                   "cascade": "cascade (3 zones)",
                                                   "cascade_nr": "cascade (no refuse zone)"}[system],
                          "travel kept %": round(kept, 1), "non-travel rejected %": round(rej, 1),
                          "n travel / non-travel": f"{n1} / {n0}"})
    lines.append(pd.DataFrame(table).to_string(index=False))
    share = 100 * (data["zone"] == "ask").mean()
    share_nr = 100 * (data["zone"] != "answer").mean()
    lat = data.loc[data["zone"] == "ask", "llm_s"]
    lines += ["", f"cascade: {share:.0f} % of queries go to the LLM (median latency "
                  f"{(f'{lat.median():.2f} s' if lat.notna().any() else '-')}), "
                  f"the rest is decided by the classifier alone (~20 ms). Without refuse zone: {share_nr:.0f} % go to the LLM."]
    wrong = data[(data["cascade"] != data["y"])][["text", "data", "y", "zone", "llm"]]
    lines += ["", f"cascade errors ({len(wrong)}), y=1 travel / 0 non-travel:",
              wrong.to_string(index=False) if len(wrong) else "none"]
    text = "\n".join(lines)
    Path(f"reports/llm_travel_judge_{args.prompt}.txt").write_text(text, encoding="utf-8")
    print("\n" + text)


if __name__ == "__main__":
    main()
