"""Module 2 - travel / non-travel filter: One-Class SVM (required) compared with two alternatives.

Methods (each gives a "travel score", higher = more likely travel):
    ocsvm   One-Class SVM on travel only (no negative ever seen)          - required by the specification
    knn     mean cosine similarity to the k nearest travel training queries - also travel only
    logreg  logistic regression trained on travel + a third of the non-travel sentences (supervised)
Representations: tfidf (char 1-4 grams + SVD) and minilm (paraphrase-multilingual-MiniLM-L12-v2).

Operating point: refusing a real travel question is worse than answering an off-topic one, so the threshold is
chosen on val to keep at least --min-kept of travel queries (default 90 %) while rejecting as much non-travel
as possible. Hyper-parameters (nu, gamma, k, C) are chosen on val with the same rule; test is touched once.

Data: travel = data/processed/{train,val,test}.csv; non-travel = ood_massive.csv (easy: alarms, music...)
+ ood_madar.csv (hard: tourist situations out of scope, rows with keep=0 ignored), split by group_id into
thirds: negatives for logreg training / val / test.

Usage:
    python scripts/train_travel_filter.py                    # tfidf + minilm
    python scripts/train_travel_filter.py --embeddings tfidf  # no download
Outputs: reports/travel_filter.txt, models/travel_filter.joblib (best method on val)
"""
import argparse
import random
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import normalize
from sklearn.svm import OneClassSVM

LANGS = ["fr", "en", "msa", "tn_ar", "tn_lat"]
MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- representations (all L2-normalized)
class TfidfSvd:
    name = "tfidf"

    def __init__(self, seed):
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), lowercase=True, sublinear_tf=True, min_df=2)
        self.svd = TruncatedSVD(n_components=200, random_state=seed)

    def fit(self, texts):
        self.svd.fit(self.vec.fit_transform(texts))
        return self

    def encode(self, texts):
        return normalize(self.svd.transform(self.vec.transform(list(texts))))


class MiniLM:
    name = "minilm"

    def __init__(self, seed):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model = SentenceTransformer(MINILM, device="cpu")

    def fit(self, texts):
        return self

    def encode(self, texts):
        return self.model.encode(list(texts), batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    def __getstate__(self):  # do not pickle the 470 MB model: it reloads from its name
        return {}

    def __setstate__(self, state):
        self.__init__(0)


# ---------------------------------------------------------------- methods: fit -> score function
def ocsvm_configs():
    for nu in [0.01, 0.05, 0.1, 0.2, 0.3]:
        for gamma in ["scale", 0.5, 1.0, 2.0, 4.0]:
            yield f"nu={nu}, gamma={gamma}", dict(nu=nu, gamma=gamma)


def ocsvm_fit(X_tr, y_tr, nu, gamma):
    clf = OneClassSVM(kernel="rbf", nu=nu, gamma=gamma).fit(X_tr[y_tr == 1])
    return clf, clf.decision_function


def knn_configs():
    for k in [1, 3, 5, 10]:
        yield f"k={k}", dict(k=k)


def knn_fit(X_tr, y_tr, k):
    travel = X_tr[y_tr == 1]

    def score(X):
        sims = X @ travel.T
        return np.sort(sims, axis=1)[:, -k:].mean(axis=1)
    return {"travel_vectors": travel, "k": k}, score


def logreg_configs():
    for C in [0.1, 1.0, 10.0]:
        yield f"C={C}", dict(C=C)


def logreg_fit(X_tr, y_tr, C):
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X_tr, y_tr)
    return clf, lambda X: clf.predict_proba(X)[:, 1]


METHODS = {"ocsvm": (ocsvm_configs, ocsvm_fit, False), "knn": (knn_configs, knn_fit, False),
           "logreg": (logreg_configs, logreg_fit, True)}  # True = uses negatives in training


# ---------------------------------------------------------------- threshold + metrics
def rates(y, pred):
    return (pred[y == 1] == 1).mean(), (pred[y == 0] == 0).mean()


def choose_threshold(y, s, min_kept):
    """Max non-travel rejection subject to travel kept >= min_kept; fallback: best macro-F1."""
    best, best_f1 = None, None
    for t in np.unique(s):
        pred = (s >= t).astype(int)
        kept, rej = rates(y, pred)
        if kept >= min_kept and (best is None or (rej, kept) > best[1:]):
            best = (t, rej, kept)
        f1 = f1_score(y, pred, average="macro")
        if best_f1 is None or f1 > best_f1[1]:
            best_f1 = (t, f1)
    return (best[0], True) if best else (best_f1[0], False)


def per_language(df, pred):
    d = df.assign(pred=pred)
    rows = []
    for lang in LANGS:
        t, o = d[(d.lang == lang) & (d.y == 1)], d[(d.lang == lang) & (d.y == 0)]
        rows.append({"lang": lang, "travel n": len(t),
                     "kept %": round(100 * (t.pred == 1).mean(), 1) if len(t) else "-",
                     "non-travel n": len(o), "rejected %": round(100 * (o.pred == 0).mean(), 1) if len(o) else "-"})
    return pd.DataFrame(rows).to_string(index=False)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--ood", type=Path, nargs="+",
                    default=[Path("data/interim/ood_massive.csv"), Path("data/interim/ood_madar.csv"),
                             Path("data/interim/ood_tunizi.csv"), Path("data/processed/ood_form.csv")])
    ap.add_argument("--embeddings", choices=["tfidf", "minilm", "both"], default="both")
    ap.add_argument("--min-kept", type=float, default=0.90, help="minimum share of travel queries kept (val)")
    ap.add_argument("--report", type=Path, default=Path("reports/travel_filter.txt"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    np.random.seed(args.seed)

    cols = ["text", "lang", "source", "y"]
    train, val, test = (load(args.data_dir / f"{s}.csv").assign(y=1)[cols] for s in ["train", "val", "test"])
    parts = []
    for path in args.ood:
        if not path.exists():
            print(f"non-travel: {path} not found, skipped")
            continue
        p = load(path)
        if "keep" in p.columns:
            p = p[p["keep"].str.strip() != "0"]
        parts.append(p.assign(y=0))
        print(f"non-travel: {len(p)} rows from {path}")
    ood = pd.concat(parts, ignore_index=True)
    # Real users' non-travel answers (form) always go to test, like their travel answers.
    ood_real = ood[ood["source"].str.startswith("form")]
    ood = ood[~ood["source"].str.startswith("form")]
    groups = sorted(ood["group_id"].unique())
    random.Random(args.seed).shuffle(groups)
    third = len(groups) // 3
    g_train, g_val = set(groups[:third]), set(groups[third:2 * third])
    neg_train = ood[ood.group_id.isin(g_train)][cols]
    val = pd.concat([val, ood[ood.group_id.isin(g_val)][cols]], ignore_index=True)
    test = pd.concat([test, ood[~ood.group_id.isin(g_train | g_val)][cols], ood_real[cols]], ignore_index=True)
    sup_train = pd.concat([train, neg_train], ignore_index=True)

    lines = [f"travel: train {len(train)} / val {val.y.sum()} / test {test.y.sum()} | non-travel (by group, thirds): "
             f"train {len(neg_train)} (logreg only) / val {(val.y == 0).sum()} / test {(test.y == 0).sum()}",
             f"sources: {dict(ood.source.value_counts())} | operating point: keep >= {100 * args.min_kept:.0f} % of "
             f"travel on val, then reject as much non-travel as possible\n"]
    reps = {"tfidf": [TfidfSvd], "minilm": [MiniLM], "both": [TfidfSvd, MiniLM]}[args.embeddings]
    summary, best_overall = [], None

    for rep_cls in reps:
        rep = rep_cls(args.seed).fit(train.text)
        print(f"encoding with {rep.name}...")
        X_sup, X_val, X_test = rep.encode(sup_train.text), rep.encode(val.text), rep.encode(test.text)
        y_sup, y_val, y_test = sup_train.y.values, val.y.values, test.y.values

        for mname, (configs, fit, supervised) in METHODS.items():
            best = None
            for desc, params in configs():
                model, score = fit(X_sup, y_sup, **params)
                s_val = score(X_val)
                thr, feasible = choose_threshold(y_val, s_val, args.min_kept)
                kept, rej = rates(y_val, (s_val >= thr).astype(int))
                key = (feasible, rej if feasible else f1_score(y_val, (s_val >= thr).astype(int), average="macro"), kept)
                if best is None or key > best[0]:
                    best = (key, desc, model, score, thr)
            key, desc, model, score, thr = best
            pred = (score(X_test) >= thr).astype(int)
            kept, rej = rates(y_test, pred)
            f1 = f1_score(y_test, pred, average="macro")
            t0 = time.perf_counter()
            for q in test.text.iloc[:100]:
                score(rep.encode([q]))
            ms = (time.perf_counter() - t0) / 100 * 1000
            d = test.assign(pred=pred)
            kept_by_source = d[d.y == 1].groupby(np.where(d[d.y == 1].source == "form", "real users (form)",
                                                       "synthetic (llm/massive/madar)")).pred.apply(
                lambda p: f"{100 * (p == 1).mean():.1f} % of {len(p)}")
            by_source = d[d.y == 0].groupby("source").pred.apply(lambda p: f"{100 * (p == 0).mean():.1f} % of {len(p)}")
            wrong_in = d[(d.y == 0) & (d.pred == 1)][["text", "lang", "source"]].head(10)
            wrong_out = d[(d.y == 1) & (d.pred == 0)][["text", "lang", "source"]].head(10)
            lines += [
                f"===== {rep.name} + {mname} ({'uses negatives' if supervised else 'travel only'}) =====",
                f"chosen on val: {desc}, threshold {thr:.4f}" + ("" if key[0] else
                                                                  f"  [could not keep {100 * args.min_kept:.0f} % of travel on val: best macro-F1 used]"),
                f"TEST: travel kept {100 * kept:.1f} % | non-travel rejected {100 * rej:.1f} % | macro-F1 {f1:.3f} | {ms:.1f} ms/query",
                "per language:", per_language(test, pred),
                "travel kept per source:", kept_by_source.to_string(),
                "non-travel rejected per source:", by_source.to_string(),
                f"non-travel wrongly accepted ({len(d[(d.y == 0) & (d.pred == 1)])}), first 10:",
                wrong_in.to_string(index=False) if len(wrong_in) else "none",
                f"travel wrongly rejected ({len(d[(d.y == 1) & (d.pred == 0)])}), first 10:",
                wrong_out.to_string(index=False) if len(wrong_out) else "none", ""]
            summary.append({"embeddings": rep.name, "method": mname, "negatives in training": "yes" if supervised else "no",
                            "params": desc, "travel kept %": round(100 * kept, 1),
                            "non-travel rejected %": round(100 * rej, 1),
                            "kept real users %": float(kept_by_source.get("real users (form)", "nan %").split(" %")[0]),
                            **{f"rejected {k} %": float(v.split(" %")[0]) for k, v in by_source.items()},
                            "macro-F1": round(f1, 3), "ms/query": round(ms, 1)})
            if best_overall is None or key > best_overall[0]:
                best_overall = (key, {"representation": rep, "method": mname, "params": desc, "model": model,
                                      "threshold": thr})
            print(f"  {rep.name} + {mname}: kept {100 * kept:.1f} %, rejected {100 * rej:.1f} %")

    table = pd.DataFrame(summary).to_string(index=False)
    lines += ["===== SUMMARY (test) =====", table,
              f"\nbest on val (saved to models/travel_filter.joblib): "
              f"{best_overall[1]['representation'].name} + {best_overall[1]['method']} ({best_overall[1]['params']})"]
    Path("models").mkdir(exist_ok=True)
    joblib.dump(best_overall[1], "models/travel_filter.joblib")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text("\n".join(lines), encoding="utf-8")
    print("\n" + "\n".join(lines[-3:]))


if __name__ == "__main__":
    main()
