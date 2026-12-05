"""Module 1 - language/dialect identification, reference baseline (not a neural model).

TF-IDF on character n-grams + logistic regression. It gives the floor that the char-CNN (from scratch)
and XLM-R must beat, and the first confusion matrix to look at.

Usage:
    python scripts/langid_baseline.py --data-dir data/processed --report reports/langid_baseline.txt
"""
import argparse
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline

LANGS = ["fr", "en", "msa", "tn_ar", "tn_lat"]


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def evaluate(model, df: pd.DataFrame, name: str) -> str:
    t0 = time.perf_counter()
    pred = model.predict(df["text"])
    ms = (time.perf_counter() - t0) / max(len(df), 1) * 1000
    labels = [l for l in LANGS if l in set(df["lang"]) | set(pred)]
    cm = pd.DataFrame(confusion_matrix(df["lang"], pred, labels=labels),
                      index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
    errors = df.assign(pred=pred).query("lang != pred")[["text", "lang", "pred", "source"]]
    return "\n".join([
        f"===== {name} ({len(df)} queries) =====",
        f"accuracy: {accuracy_score(df['lang'], pred):.3f}   |   {ms:.3f} ms per query",
        classification_report(df["lang"], pred, labels=labels, digits=3, zero_division=0),
        "confusion matrix:", cm.to_string(),
        f"\nerrors ({len(errors)}):", errors.to_string(index=False) if len(errors) else "none",
        "",
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--report", type=Path, default=Path("reports/langid_baseline.txt"))
    args = ap.parse_args()

    train, val, test = (load(args.data_dir / f"{s}.csv") for s in ["train", "val", "test"])
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), lowercase=True, sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=2000, C=10),
    )
    t0 = time.perf_counter()
    model.fit(train["text"], train["lang"])
    fit_s = time.perf_counter() - t0
    n_feat = len(model[0].vocabulary_)

    report = "\n".join([
        f"TF-IDF char 1-4 grams + logistic regression | {n_feat} features | trained in {fit_s:.1f} s on {len(train)} queries\n",
        evaluate(model, val, "VAL"),
        evaluate(model, test, "TEST"),
    ])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
