"""Module 3 cascade: the classifier decides when it is confident, the LLM picks the intent when it is not.

Same idea as module 2: the TF-IDF classifier is fast and free but reaches ~56-65 % on real users; an LLM reads
meaning ("where can I have a calm trip?" -> suggestion_destination) but costs a call. This script measures, on the
test set, the accuracy of the classifier alone, the LLM alone, and the cascade for several confidence thresholds
tau (classifier if its top probability >= tau, otherwise the LLM), with the share of LLM calls each needs.

The classifier is trained on train.csv only (synthetic), so every test query is unseen, real users included.
tau is a design choice read from the table (accuracy vs LLM calls); the chosen value is written to
models/category_cascade.json and used by src/pipeline.py.

Usage (from the project root):
    python scripts/llm_category_cascade.py
    python scripts/llm_category_cascade.py --model qwen/qwen3.8-27b       # other Groq model = separate quota
    python scripts/llm_category_cascade.py --choose 0.6                   # save tau = 0.6 for the chatbot
    python scripts/llm_category_cascade.py --prompt v1                    # first prompt (cached, no new call)
Outputs: reports/llm_category_cascade_<prompt>.txt, reports/llm_category_both_wrong_<prompt>.csv (all rows both
models get wrong, to review labels), cache reports/llm_category_cache.csv (one answer per model + prompt + text).
Real users = 126 queries: one query = 0.8 point, so the 95 % bootstrap interval is printed next to the main scores.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import train_category as tc  # noqa: E402
from src.llm import judge_category, load_env  # noqa: E402

TAUS = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01]


def boot_ci(correct, n: int = 2000, seed: int = 0) -> str:
    """95 % bootstrap interval of a mean of 0/1 values, as '[lo-hi]'."""
    c = np.asarray(correct, dtype=float)
    if len(c) == 0:
        return "[-]"
    rng = np.random.default_rng(seed)
    means = rng.choice(c, size=(n, len(c))).mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return f"[{lo:.2f}-{hi:.2f}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--provider", default="groq", choices=["groq", "gemini", "nvidia"])
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--prompt", default="v2", choices=["v1", "v2"], help="LLM prompt (src/llm.py CATEGORY_PROMPTS)")
    ap.add_argument("--sleep", type=float, default=2.2)
    ap.add_argument("--choose", type=float, help="write this tau to models/category_cascade.json")
    args = ap.parse_args()

    train, val, test = (tc.load(args.data_dir / f"{s}.csv") for s in ["train", "val", "test"])
    X = lambda df: [tc.preprocess(t, "entities") for t in df["text"]]
    clf = tc.TfidfModel().fit(X(train), list(train["subcategory"]), None, None, 42)
    proba = clf.pipe.predict_proba(X(test))
    test = test.assign(clf=clf.pipe.classes_[proba.argmax(1)], conf=proba.max(1))

    cache_path = Path("reports/llm_category_cache.csv")
    cache = (pd.read_csv(cache_path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
             if cache_path.exists() else pd.DataFrame(columns=["model", "prompt", "text", "label", "raw", "latency_s"]))
    if "prompt" not in cache.columns:                  # answers cached before prompt v2 were all made with v1
        cache.insert(1, "prompt", "v1")
    key = lambda m, t: (m, args.prompt, t)
    done = {(m, p, t): r for m, p, t, r in zip(cache["model"], cache["prompt"], cache["text"],
                                               cache.to_dict("records"))}
    env, errors = load_env(), 0
    todo = [t for t in dict.fromkeys(test["text"]) if key(args.model, t) not in done]
    print(f"prompt {args.prompt} | {len(test)} test queries ({(test.source == 'form').sum()} real) | "
          f"{len(todo)} LLM calls to make "
          f"(~{len(todo) * (args.sleep + 1) / 60:.0f} min)")
    for i, text in enumerate(todo, 1):
        r = judge_category(text, args.provider, args.model, env, prompt=args.prompt)
        if r["error"]:
            errors += 1
            print(f"  error: {r['error'][:120]}")
            if "429" in r["error"]:
                time.sleep(30)
            if errors >= 10:
                print("too many errors, stopping (cached answers are kept, rerun to resume)")
                break
            continue
        done[key(args.model, text)] = {"model": args.model, "prompt": args.prompt, "text": text,
                                       "label": r["label"] or "",
                                    "raw": r["raw"], "latency_s": str(r["latency_s"])}
        pd.DataFrame(list(done.values())).to_csv(cache_path, index=False, encoding="utf-8-sig")
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}")
        time.sleep(args.sleep)

    test["llm"] = [done.get(key(args.model, t), {}).get("label", "") for t in test["text"]]
    no_llm = (test["llm"] == "").sum()
    if no_llm:
        print(f"{no_llm} queries without a usable LLM label: the classifier decides for them")
    test["llm"] = np.where(test["llm"] == "", test["clf"], test["llm"])

    rows = []
    for tau in TAUS:
        use_llm = test["conf"] < tau
        pred = np.where(use_llm, test["llm"], test["clf"])
        row = {"tau": "classifier only" if tau == 0 else "LLM only" if tau > 1 else tau,
               "LLM calls %": round(100 * use_llm.mean(), 1)}
        for name, m in (("real users", test.source == "form"), ("synthetic", test.source != "form")):
            ok = pred[m] == test.loc[m, "subcategory"].values
            cat_ok = [tc.CAT_OF[p] == tc.CAT_OF[t] for p, t in zip(pred[m], test.loc[m, "subcategory"])]
            row[f"{name} sub acc"] = round(ok.mean(), 3)
            row[f"{name} cat acc"] = round(float(np.mean(cat_ok)), 3)
            if name == "real users":
                row["real sub 95% CI"] = boot_ci(ok)
        # macro over languages (tn_lat is ~half of the test set and would dominate a plain average)
        row["macro-lang sub acc"] = round(float(np.mean(
            [(pred[g.index] == g.subcategory).mean() for _, g in test.groupby("lang")])), 3)
        rows.append(row)
    table = pd.DataFrame(rows)

    tau_show = args.choose if args.choose is not None else 0.6
    test["cascade"] = np.where(test["conf"] < tau_show, test["llm"], test["clf"])
    by_lang = []
    for lang, g in test.groupby("lang"):
        by_lang.append({"lang": lang, "n": len(g), "classifier": round((g.clf == g.subcategory).mean(), 3),
                        "LLM": round((g.llm == g.subcategory).mean(), 3),
                        f"cascade tau={tau_show}": round((g.cascade == g.subcategory).mean(), 3)})
    disagree = test[(test.llm != test.subcategory) & (test.clf != test.subcategory)]
    disagree[["id", "text", "lang", "subcategory", "clf", "conf", "llm", "source"]].to_csv(
        f"reports/llm_category_both_wrong_{args.prompt}.csv", index=False, encoding="utf-8-sig")
    lines = [f"Module 3 cascade | classifier: tfidf + mask entities trained on train.csv | LLM: {args.provider} "
             f"{args.model} prompt {args.prompt} | test: {len(test)} queries", "", table.to_string(index=False), "",
             "accuracy by language (subcategory):",
             pd.DataFrame(by_lang).to_string(index=False), "",
             f"both wrong ({len(disagree)}): often unclear or doubtful labels (all in "
             f"reports/llm_category_both_wrong_{args.prompt}.csv), first 20:",
             disagree[["text", "subcategory", "clf", "llm", "source"]].head(20).to_string(index=False)]
    text = "\n".join(lines)
    Path(f"reports/llm_category_cascade_{args.prompt}.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    if args.choose is not None:
        Path("models").mkdir(exist_ok=True)
        Path("models/category_cascade.json").write_text(json.dumps(
            {"tau": args.choose, "provider": args.provider, "model": args.model, "prompt": args.prompt},
            indent=2), encoding="utf-8")
        print(f"\nmodels/category_cascade.json: tau = {args.choose}, prompt {args.prompt}")


if __name__ == "__main__":
    main()
