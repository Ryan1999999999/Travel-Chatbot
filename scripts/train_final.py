"""Train the models the chatbot uses, on ALL annotated data (synthetic + every real form answer).

The evaluation is done elsewhere (train/val/test scripts and the cross-validation by respondent of
real_user_curve.py / travel_filter_real.py). Here nothing is held out: the learning curve showed that every real
query helps, so the deployed models see them all. The scores to report are the cross-validation ones.

    module 1  language ID   TF-IDF char 1-4 grams + logistic regression           -> models/langid.joblib
    module 3  category      TF-IDF word+char + logistic regression, mask=entities -> models/category.joblib
    module 2  travel filter re-saved from models/travel_filter.joblib (travel_filter_real.py --save) in a format
                            that does not depend on the training scripts         -> models/filter_final.joblib
A manifest (models/manifest.json) records the data sizes and settings.

Usage (from the project root, after make_splits.py and travel_filter_real.py --save):
    python scripts/train_final.py
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))     # unpickling the module 2 file needs train_travel_filter.MiniLM
sys.path.insert(0, str(ROOT))
from src.textprep import preprocess  # noqa: E402
import train_category as tc  # noqa: E402

MINILM = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def main() -> None:
    data_dir, models = Path("data/processed"), Path("models")
    models.mkdir(exist_ok=True)
    df = pd.concat([tc.load(data_dir / f"{s}.csv") for s in ["train", "val", "test"]], ignore_index=True)
    n_form = int((df["source"] == "form").sum())
    print(f"{len(df)} travel queries ({n_form} real form answers)")

    t0 = time.perf_counter()
    langid = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), lowercase=True, sublinear_tf=True, min_df=2),
        LogisticRegression(max_iter=2000, C=10)).fit(df["text"], df["lang"])
    joblib.dump({"pipe": langid, "labels": list(langid.classes_)}, models / "langid.joblib")
    print(f"module 1 language ID trained ({time.perf_counter() - t0:.1f} s)")

    t0 = time.perf_counter()
    X = [preprocess(t, "entities") for t in df["text"]]
    feats = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                 token_pattern=r"<\w+>|\w+")),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
    ])
    cat = make_pipeline(feats, LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))
    cat.fit(X, df["subcategory"])
    joblib.dump({"pipe": cat, "mask": "entities", "taxonomy": tc.TAXONOMY}, models / "category.joblib")
    print(f"module 3 category trained ({time.perf_counter() - t0:.1f} s)")

    flt = joblib.load(models / "travel_filter.joblib")
    if flt.get("method") != "logreg" or "t_high" not in flt:
        sys.exit("models/travel_filter.joblib is not the setting-C logreg filter: run "
                 "python scripts/travel_filter_real.py --save first")
    joblib.dump({"encoder": MINILM, "clf": flt["model"], "threshold": flt["threshold"], "t_low": flt["t_low"],
                 "t_high": flt["t_high"], "trained_on": flt.get("trained_on", "")}, models / "filter_final.joblib")
    print(f"module 2 filter re-saved (threshold {flt['threshold']:.3f}, answer zone >= {flt['t_high']:.3f})")

    manifest = {"trained_at": datetime.now().isoformat(timespec="seconds"), "n_travel_queries": len(df),
                "n_real_form_answers": n_form, "by_lang": df["lang"].value_counts().to_dict(),
                "langid": "tfidf char 1-4 + logreg C=10",
                "category": "tfidf word 1-2 + char_wb 2-5 + logreg C=10 balanced, mask=entities",
                "filter": f"{MINILM} + logreg C=10 (setting C), LLM judge for scores below t_high"}
    (models / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("models/manifest.json written")


if __name__ == "__main__":
    main()
