"""Learning curve on REAL user queries: how much does adding real (form) data to training help?

Until now every form answer was in test, so the models never saw a real Tunisian query during training
(only MASSIVE / MADAR / LLM sentences). This script measures what a few real users are worth.

Protocol (cross-validation by respondent, so no person is ever in train and test at the same time):
    1. The form respondents (group_id) are shuffled and cut into K folds (default 4).
    2. For each fold: its respondents are the test set. From the other respondents, the first n are added
       to the normal training data (train.csv), for n in 0, 5, 10, all.
    3. Each form query is predicted exactly once per n, so the scores are pooled over all real queries.
    4. Everything is repeated with several respondent shuffles (default 3) -> mean +/- std.
n = 0 is the current setting (synthetic training only). The validation set (early stopping, C choice) stays
the synthetic val.csv, so nothing real is used for model selection.

Tasks
    category   module 3, subcategory + category accuracy (models: tfidf, cnn, minilm; mask=entities)
    langid     module 1, language accuracy (TF-IDF char 1-4 grams + logistic regression)

Usage (from the project root):
    python scripts/real_user_curve.py
    python scripts/real_user_curve.py --models tfidf minilm --repeats 5
Outputs: reports/real_user_curve.txt, reports/real_user_curve.csv (+ reports/real_user_curve.png if matplotlib)
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import train_category as tc  # noqa: E402


def langid_model():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), lowercase=True, sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=2000, C=10))


_EMB_CACHE: dict = {}


def cached_minilm():
    """MiniLM model whose sentence embeddings are computed once per text (the encoder is frozen anyway)."""
    m = tc.MiniLMModel()
    raw = m._enc

    def enc(texts):
        texts = list(texts)
        todo = [t for t in dict.fromkeys(texts) if t not in _EMB_CACHE]
        if todo:
            for t, e in zip(todo, raw(todo)):
                _EMB_CACHE[t] = e
        return np.stack([_EMB_CACHE[t] for t in texts])

    m._enc = enc
    return m


def make_model(name, seed):
    if name == "tfidf":
        return tc.TfidfModel()
    if name == "minilm":
        return cached_minilm()
    return tc.NeuralModel(name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--models", nargs="+", default=["tfidf", "cnn", "minilm"],
                    choices=["tfidf", "cnn", "bilstm", "minilm"])
    ap.add_argument("--mask", choices=["none", "entities"], default="entities")
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--sizes", type=int, nargs="+", default=[0, 5, 10, -1], help="-1 = all other respondents")
    args = ap.parse_args()

    train, val = tc.load(args.data_dir / "train.csv"), tc.load(args.data_dir / "val.csv")
    test_all = tc.load(args.data_dir / "test.csv")
    form = test_all[test_all["source"] == "form"].reset_index(drop=True)
    respondents = sorted(form["group_id"].unique())
    print(f"{len(train)} train / {len(val)} val (synthetic) | {len(form)} real queries from "
          f"{len(respondents)} respondents | {args.folds} folds x {args.repeats} repeats")

    prep = {}
    for df in (train, val, form):
        for t in df["text"]:
            if t not in prep:
                prep[t] = tc.preprocess(t, args.mask)
    P = lambda df: [prep[t] for t in df["text"]]

    rows = []           # one row per (repeat, fold, task, model, n) with counts of correct predictions
    t_start = time.perf_counter()
    for rep in range(args.repeats):
        order = respondents[:]
        random.Random(1000 + rep).shuffle(order)
        chunks = [order[i::args.folds] for i in range(args.folds)]
        for f, held in enumerate(chunks):
            pool = [r for c in chunks if c is not held for r in c]
            test = form[form["group_id"].isin(held)]
            sizes = sorted({len(pool) if s < 0 else min(s, len(pool)) for s in args.sizes})
            for n in sizes:
                added = form[form["group_id"].isin(pool[:n])]
                tr = pd.concat([train, added], ignore_index=True)
                base = {"repeat": rep, "fold": f, "n_resp": n, "n_real_added": len(added), "n_test": len(test)}

                lid = langid_model().fit(tr["text"], tr["lang"])
                rows.append({**base, "task": "langid", "model": "tfidf_char",
                             "correct": int((lid.predict(test["text"]) == test["lang"].values).sum()),
                             "correct_cat": np.nan})

                for name in args.models:
                    seed = 42 + rep
                    tc.set_seed(seed)
                    m = make_model(name, seed).fit(P(tr), list(tr["subcategory"]), P(val), list(val["subcategory"]),
                                                   seed)
                    pred = m.predict(P(test))
                    true = list(test["subcategory"])
                    rows.append({**base, "task": "category", "model": name,
                                 "correct": sum(p == t for p, t in zip(pred, true)),
                                 "correct_cat": sum(tc.CAT_OF[p] == tc.CAT_OF[t] for p, t in zip(pred, true))})
                print(f"repeat {rep} fold {f}: n={n:2d} respondents (+{len(added):3d} real queries) done "
                      f"[{time.perf_counter() - t_start:.0f} s]")

    raw = pd.DataFrame(rows)
    # pool over folds inside a repeat (every real query predicted once), then mean/std over repeats
    n_label = raw.groupby(["repeat", "fold"])["n_resp"].transform(lambda s: s.rank(method="dense").astype(int))
    raw["point"] = n_label
    per_rep = (raw.groupby(["task", "model", "point", "repeat"])
               .agg(n_resp=("n_resp", "mean"), n_real_added=("n_real_added", "mean"),
                    correct=("correct", "sum"), correct_cat=("correct_cat", "sum"), n=("n_test", "sum"))
               .reset_index())
    per_rep["acc"] = per_rep["correct"] / per_rep["n"]
    per_rep["cat_acc"] = np.where(per_rep["task"] == "category", per_rep["correct_cat"] / per_rep["n"], np.nan)
    summ = (per_rep.groupby(["task", "model", "point"])
            .agg(respondents_added=("n_resp", "mean"), real_queries_added=("n_real_added", "mean"),
                 acc=("acc", "mean"), acc_std=("acc", "std"), cat_acc=("cat_acc", "mean"),
                 cat_acc_std=("cat_acc", "std"))
            .reset_index().drop(columns="point").round(3))
    summ["respondents_added"] = summ["respondents_added"].round(1)
    summ["real_queries_added"] = summ["real_queries_added"].round(0).astype(int)

    out = Path("reports")
    out.mkdir(exist_ok=True)
    summ.to_csv(out / "real_user_curve.csv", index=False, encoding="utf-8")
    text = "\n".join([
        "Learning curve on real user queries (cross-validation by respondent)",
        f"{len(form)} real queries, {len(respondents)} respondents, {args.folds} folds x {args.repeats} repeats, "
        f"mask={args.mask}. acc = subcategory accuracy (category task) or language accuracy (langid task).",
        "respondents_added = 0 is the current setup (synthetic training data only).", "",
        summ.to_string(index=False)])
    (out / "real_user_curve.txt").write_text(text, encoding="utf-8")
    print("\n" + text)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for (task, model), g in summ.groupby(["task", "model"]):
            ax = axes[0] if task == "category" else axes[1]
            ax.errorbar(g["real_queries_added"], g["acc"], yerr=g["acc_std"].fillna(0), marker="o",
                        capsize=3, label=model)
        axes[0].set_title("Module 3: subcategory accuracy on real users")
        axes[1].set_title("Module 1: language accuracy on real users")
        for ax in axes:
            ax.set_xlabel("real queries added to training")
            ax.set_ylabel("accuracy")
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / "real_user_curve.png", dpi=150)
        print(f"plot -> {out / 'real_user_curve.png'}")
    except ImportError:
        print("(matplotlib not installed: no plot)")


if __name__ == "__main__":
    main()
