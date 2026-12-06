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
Outputs: reports/llm_category_cascade.txt (+ cache reports/llm_category_cache.csv)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--provider", default="groq", choices=["groq", "gemini", "nvidia"])
    ap.add_argument("--model", default="openai/gpt-oss-120b")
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
             if cache_path.exists() else pd.DataFrame(columns=["model", "text", "label", "raw", "latency_s"]))
    done = {(m, t): r for m, t, r in zip(cache["model"], cache["text"], cache.to_dict("records"))}
    env, errors = load_env(), 0
    todo = [t for t in dict.fromkeys(test["text"]) if (args.model, t) not in done]
    print(f"{len(test)} test queries ({(test.source == 'form').sum()} real) | {len(todo)} LLM calls to make "
          f"(~{len(todo) * (args.sleep + 1) / 60:.0f} min)")
    for i, text in enumerate(todo, 1):
        r = judge_category(text, args.provider, args.model, env)
        if r["error"]:
            errors += 1
            print(f"  error: {r['error'][:120]}")
            if "429" in r["error"]:
                time.sleep(30)
            if errors >= 10:
                print("too many errors, stopping (cached answers are kept, rerun to resume)")
                break
            continue
        done[(args.model, text)] = {"model": args.model, "text": text, "label": r["label"] or "",
                                    "raw": r["raw"], "latency_s": str(r["latency_s"])}
        pd.DataFrame(list(done.values())).to_csv(cache_path, index=False, encoding="utf-8-sig")
        if i % 25 == 0:
            print(f"  {i}/{len(todo)}")
        time.sleep(args.sleep)

    test["llm"] = [done.get((args.model, t), {}).get("label", "") for t in test["text"]]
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
        rows.append(row)
    table = pd.DataFrame(rows)

    by_lang = []
    for lang, g in test.groupby("lang"):
        by_lang.append({"lang": lang, "n": len(g), "classifier": round((g.clf == g.subcategory).mean(), 3),
                        "LLM": round((g.llm == g.subcategory).mean(), 3)})
    disagree = test[(test.llm != test.subcategory) & (test.clf != test.subcategory)]
    lines = [f"Module 3 cascade | classifier: tfidf + mask entities trained on train.csv | LLM: {args.provider} "
             f"{args.model}", "", table.to_string(index=False), "", "accuracy by language (alone):",
             pd.DataFrame(by_lang).to_string(index=False), "",
             f"both wrong ({len(disagree)}): often unclear or doubtful labels, first 20:",
             disagree[["text", "subcategory", "clf", "llm", "source"]].head(20).to_string(index=False)]
    text = "\n".join(lines)
    Path("reports/llm_category_cascade.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    if args.choose is not None:
        Path("models").mkdir(exist_ok=True)
        Path("models/category_cascade.json").write_text(json.dumps(
            {"tau": args.choose, "provider": args.provider, "model": args.model}, indent=2), encoding="utf-8")
        print(f"\nmodels/category_cascade.json: tau = {args.choose}")


if __name__ == "__main__":
    main()
