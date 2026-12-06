"""Module 2 with real users: does adding real travel questions fix the "informal Arabizi = non-travel" shortcut?

Finding that motivates this script (train_travel_filter.py): MiniLM + logreg keeps 97 % of French travel queries
but only ~67 % of REAL users' travel queries, because its Arabizi negatives (TUNIZI) are informal and its Arabizi
positives (LLM) are clean. The threshold was also calibrated on synthetic val only.

Protocol: cross-validation by respondent (4 folds x 3 repeats), like real_user_curve.py. Real form rows (travel
AND the 16 hors_voyage answers) of the held-out respondents are the real test set. The other respondents are cut
into 2/3 "real train" and 1/3 "real calibration". Three settings:
    A  synthetic       train = synthetic only,           threshold calibrated on synthetic val     (= current)
    B  +real train     train = synthetic + real train,   threshold calibrated on synthetic val
    C  +real calib     train = synthetic + real train,   threshold calibrated on synthetic val + real calibration
B vs A = effect of real training data; C vs B = effect of calibrating on real users.

Decision rules (all thresholds chosen on calibration data, never on test):
    binary   keep the query if score >= t, with t = keep >= --min-kept (90 %) of travel in EVERY calibration
             group (synthetic val, and real calibration in C), rejecting as much non-travel as possible.
    3 zones  score >= t_high -> answer | t_low <= score < t_high -> ask "is your question about a trip?" |
             score < t_low -> refuse. t_low: refuse at most --max-refused (3 %) of calibration travel queries;
             t_high: answer at most --max-answered-ood (5 %) of calibration non-travel queries.

Usage (from the project root):
    python scripts/travel_filter_real.py
    python scripts/travel_filter_real.py --methods logreg knn --repeats 5
Outputs: reports/travel_filter_real.txt, reports/travel_filter_real.csv, reports/travel_filter_real_rows.csv
(held-out scores of setting C + logreg, for the LLM cascade), and with --save the final filter
(setting C, method logreg, trained on ALL data, thresholds = mean over folds) in models/travel_filter.joblib.
"""
import argparse
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import train_travel_filter as tf  # noqa: E402

COLS = ["text", "lang", "source", "group_id", "y"]
# hyper-parameters fixed to the values chosen on val by train_travel_filter.py (MiniLM row of its summary)
PARAMS = {"logreg": "C=10", "knn": "k=3", "ocsvm": "nu=0.01, gamma=4.0"}


def fit_method(method, X, y):
    """Returns a score function (higher = more likely travel)."""
    if method == "logreg":
        clf = LogisticRegression(C=10.0, class_weight="balanced", max_iter=3000).fit(X, y)
        return clf, lambda Z: clf.predict_proba(Z)[:, 1]
    if method == "knn":
        travel = X[y == 1]
        return {"travel_vectors": travel, "k": 3}, lambda Z: np.sort(Z @ travel.T, axis=1)[:, -3:].mean(axis=1)
    clf = OneClassSVM(kernel="rbf", nu=0.01, gamma=4.0).fit(X[y == 1])
    return clf, clf.decision_function


def calibrate(travel_groups, nontravel, min_kept, max_refused, max_answered_ood):
    """travel_groups: list of score arrays (each group must keep >= min_kept). nontravel: scores of non-travel."""
    t_bin = min(np.quantile(s, 1 - min_kept, method="lower") for s in travel_groups if len(s))
    t_low = min(np.quantile(s, max_refused, method="lower") for s in travel_groups if len(s))
    t_high = np.quantile(nontravel, 1 - max_answered_ood, method="higher") + 1e-9
    return t_bin, t_low, max(t_high, t_low)


def zones(s, t_low, t_high):
    return np.where(s >= t_high, "answer", np.where(s >= t_low, "ask", "refuse"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--ood", type=Path, nargs="+",
                    default=[Path("data/interim/ood_massive.csv"), Path("data/interim/ood_madar.csv"),
                             Path("data/interim/ood_tunizi.csv"), Path("data/processed/ood_form.csv")])
    ap.add_argument("--embeddings", choices=["minilm", "tfidf"], default="minilm")
    ap.add_argument("--methods", nargs="+", default=["logreg", "knn", "ocsvm"], choices=["logreg", "knn", "ocsvm"])
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--min-kept", type=float, default=0.90)
    ap.add_argument("--max-refused", type=float, default=0.03)
    ap.add_argument("--max-answered-ood", type=float, default=0.05)
    ap.add_argument("--save", action="store_true", help="train the final filter on all data and save it")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # ---- data: same synthetic split as train_travel_filter.py (same seed -> same thirds of non-travel groups)
    train, val, test = (tf.load(args.data_dir / f"{s}.csv").assign(y=1)[COLS] for s in ["train", "val", "test"])
    parts = []
    for path in args.ood:
        if path.exists():
            p = tf.load(path)
            if "keep" in p.columns:
                p = p[p["keep"].str.strip() != "0"]
            parts.append(p.assign(y=0))
    ood = pd.concat(parts, ignore_index=True)
    ood_real = ood[ood["source"].str.startswith("form")][COLS]
    ood = ood[~ood["source"].str.startswith("form")]
    groups = sorted(ood["group_id"].unique())
    random.Random(args.seed).shuffle(groups)
    third = len(groups) // 3
    g_train, g_val = set(groups[:third]), set(groups[third:2 * third])
    neg_train = ood[ood.group_id.isin(g_train)][COLS]
    val = pd.concat([val, ood[ood.group_id.isin(g_val)][COLS]], ignore_index=True)
    syn_test = pd.concat([test[test.source != "form"], ood[~ood.group_id.isin(g_train | g_val)][COLS]],
                         ignore_index=True)
    syn_train = pd.concat([train, neg_train], ignore_index=True)
    real = pd.concat([test[test.source == "form"], ood_real], ignore_index=True)
    respondents = sorted(real["group_id"].unique())
    print(f"synthetic: train {len(syn_train)} | val {len(val)} | test {len(syn_test)} || real: "
          f"{int(real.y.sum())} travel + {int((real.y == 0).sum())} non-travel from {len(respondents)} respondents")

    # ---- embeddings (MiniLM is frozen -> encode every text once)
    if args.embeddings == "minilm":
        enc = tf.MiniLM(args.seed)
        all_texts = list(dict.fromkeys(pd.concat([syn_train, val, syn_test, real]).text))
        print(f"encoding {len(all_texts)} texts with MiniLM...")
        E = dict(zip(all_texts, enc.encode(all_texts)))
        encode_fit = lambda tr_texts: (lambda texts: np.stack([E[t] for t in texts]))
    else:
        def encode_fit(tr_texts):
            rep = tf.TfidfSvd(args.seed).fit(tr_texts)
            return rep.encode

    rows, thresholds, dump = [], [], []
    for rep_i in range(args.repeats):
        order = respondents[:]
        random.Random(2000 + rep_i).shuffle(order)
        chunks = [order[i::args.folds] for i in range(args.folds)]
        for f, held in enumerate(chunks):
            others = [r for c in chunks if c is not held for r in c]
            n_cal = max(1, len(others) // 3)
            r_cal, r_tr = set(others[:n_cal]), set(others[n_cal:])
            r_test = real[real.group_id.isin(held)]
            r_train, r_calib = real[real.group_id.isin(r_tr)], real[real.group_id.isin(r_cal)]

            for setting in ["A synthetic", "B +real train", "C +real calib"]:
                tr = syn_train if setting.startswith("A") else pd.concat([syn_train, r_train], ignore_index=True)
                enc_fn = encode_fit(list(tr.text))
                X_tr = enc_fn(list(tr.text))
                for method in args.methods:
                    _, score = fit_method(method, X_tr, tr.y.values)
                    s_val = score(enc_fn(list(val.text)))
                    travel_groups = [s_val[val.y.values == 1]]
                    nontravel = s_val[val.y.values == 0]
                    if setting.startswith("C"):
                        s_cal = score(enc_fn(list(r_calib.text)))
                        travel_groups.append(s_cal[r_calib.y.values == 1])
                        nontravel = np.concatenate([nontravel, s_cal[r_calib.y.values == 0]])
                    t_bin, t_low, t_high = calibrate(travel_groups, nontravel, args.min_kept, args.max_refused,
                                                     args.max_answered_ood)
                    if setting.startswith("C") and method == "logreg":
                        thresholds.append((t_bin, t_low, t_high))
                    for name, d in (("real", r_test), ("synthetic", syn_test)):
                        s = score(enc_fn(list(d.text)))
                        z = zones(s, t_low, t_high)
                        if rep_i == 0 and setting.startswith("C") and method == "logreg" and (name == "real" or f == 0):
                            dump.append(d.assign(data=name, fold=f, score=s, zone=z, t_low=t_low, t_high=t_high,
                                                 t_bin=t_bin)[["text", "lang", "source", "group_id", "y", "data",
                                                               "fold", "score", "zone", "t_bin", "t_low", "t_high"]])
                        for y, kind in ((1, "travel"), (0, "nontravel")):
                            m = d.y.values == y
                            rows.append({"repeat": rep_i, "fold": f, "setting": setting, "method": method,
                                         "data": name, "kind": kind, "n": int(m.sum()),
                                         "kept": int((s[m] >= t_bin).sum()),
                                         "answer": int((z[m] == "answer").sum()), "ask": int((z[m] == "ask").sum()),
                                         "refuse": int((z[m] == "refuse").sum())})
            print(f"repeat {rep_i} fold {f} done ({len(held)} held-out respondents)")

    raw = pd.DataFrame(rows)
    # real: pooled over folds (each real query once per repeat); synthetic: summed over folds (same rows each fold)
    agg = raw.groupby(["setting", "method", "data", "kind", "repeat"])[["n", "kept", "answer", "ask", "refuse"]].sum()
    for c in ["kept", "answer", "ask", "refuse"]:
        agg[c + " %"] = 100 * agg[c] / agg["n"]
    pct = agg[[c for c in agg.columns if c.endswith("%")]].groupby(level=[0, 1, 2, 3])
    mean, std = pct.mean(), pct.std().fillna(0)

    def cell(key, col, flip=False):
        m = 100 - mean.loc[key, col] if flip else mean.loc[key, col]
        return f"{m:.1f} ± {std.loc[key, col]:.1f}"

    table = []
    for setting in ["A synthetic", "B +real train", "C +real calib"]:
        for method in args.methods:
            k = lambda data, kind: (setting, method, data, kind)
            table.append({
                "setting": setting, "method": f"{args.embeddings}+{method}",
                "REAL travel kept %": cell(k("real", "travel"), "kept %"),
                "REAL non-travel rejected %": f"{100 - mean.loc[k('real', 'nontravel'), 'kept %']:.1f}",
                "SYN travel kept %": cell(k("synthetic", "travel"), "kept %"),
                "SYN non-travel rejected %": cell(k("synthetic", "nontravel"), "kept %", flip=True),
                "3z REAL travel answer/ask/refuse %": "/".join(
                    f"{mean.loc[k('real', 'travel'), c + ' %']:.0f}" for c in ["answer", "ask", "refuse"]),
                "3z non-travel answer/ask/refuse % (real | syn)": " | ".join(
                    "/".join(f"{mean.loc[k(d, 'nontravel'), c + ' %']:.0f}" for c in ["answer", "ask", "refuse"])
                    for d in ["real", "synthetic"]),
            })
    table = pd.DataFrame(table)
    n_real_ood = int((real.y == 0).sum())
    text = "\n".join([
        "Module 2 with real users - cross-validation by respondent "
        f"({args.folds} folds x {args.repeats} repeats, mean ± std over repeats)",
        f"binary rule: keep >= {100 * args.min_kept:.0f} % of travel in each calibration group | 3 zones: refuse <= "
        f"{100 * args.max_refused:.0f} % of calibration travel, answer <= {100 * args.max_answered_ood:.0f} % of "
        f"calibration non-travel",
        f"REAL non-travel = only {n_real_ood} form answers (pooled, no std): read it as an indication, not a measure.",
        "", table.to_string(index=False)])

    if args.save and thresholds:
        t = np.array(thresholds).mean(axis=0)
        full = pd.concat([syn_train, real], ignore_index=True)
        enc_fn = encode_fit(list(full.text))
        clf, _ = fit_method("logreg", enc_fn(list(full.text)), full.y.values)
        rep_obj = tf.MiniLM(args.seed) if args.embeddings == "minilm" else None
        joblib.dump({"representation": rep_obj, "method": "logreg", "params": PARAMS["logreg"], "model": clf,
                     "threshold": float(t[0]), "t_low": float(t[1]), "t_high": float(t[2]),
                     "trained_on": "synthetic + all real form answers (setting C)"}, "models/travel_filter.joblib")
        text += (f"\n\nsaved models/travel_filter.joblib: {args.embeddings} + logreg trained on all data, "
                 f"threshold {t[0]:.3f}, t_low {t[1]:.3f}, t_high {t[2]:.3f} (mean over folds)")

    out = Path("reports")
    out.mkdir(exist_ok=True)
    (out / "travel_filter_real.txt").write_text(text, encoding="utf-8")
    table.to_csv(out / "travel_filter_real.csv", index=False, encoding="utf-8")
    if dump:   # held-out scores of setting C + logreg (repeat 0), used by llm_travel_judge.py for the cascade
        pd.concat(dump, ignore_index=True).to_csv(out / "travel_filter_real_rows.csv", index=False,
                                                  encoding="utf-8-sig")
    print("\n" + text)


if __name__ == "__main__":
    main()
