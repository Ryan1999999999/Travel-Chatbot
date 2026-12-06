"""Module 3 - category / subcategory classifier (15 subcategories -> 5 categories), all 5 languages in one model.

Models
    tfidf    word 1-2 grams + char 2-5 grams, logistic regression        (baseline, not neural)
    cnn      character CNN trained from scratch (widths 3, 4, 5, 7)
    bilstm   character BiLSTM trained from scratch, max-pooled over time
    minilm   pretrained multilingual sentence embeddings (frozen) + logistic regression (transfer across languages)
    routed   language-routed ensemble: a language identifier (module 1 baseline) predicts the language, then the
             query goes to tfidf or minilm. Which model handles which language is chosen on VAL (accuracy per
             predicted language), never on test. Routing uses the PREDICTED language, as in the real pipeline.
Ablation
    --mask none      raw (normalized) text
    --mask entities  places -> <loc>, dates -> <date> (module 4), so the model cannot rely on "Djerba" or "juillet"
The subcategory is predicted; the category follows from the taxonomy, so both levels are always consistent.
Neural models run with several seeds (mean +/- std). Early stopping on val macro-F1 (subcategory).

Usage (from the project root):
    python scripts/train_category.py --model tfidf
    python scripts/train_category.py --model cnn --mask entities
    python scripts/train_category.py --model bilstm --seeds 42 43 44
Outputs: reports/category_<model>_<mask>.txt and one row per run appended to reports/category_summary.csv
"""
import argparse
import csv
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.textprep import preprocess  # noqa: E402,F401  (shared with src/pipeline.py)

TAXONOMY = {
    "transport": ["vols", "train_bus_louage", "voiture_taxi"],
    "hebergement": ["recherche_hotel", "prix_disponibilite", "services_equipements"],
    "meteo_saison": ["meteo_prevision", "meilleure_periode", "climat_general"],
    "budget_change": ["taux_change", "cout_estime", "paiement_budget"],
    "destinations_activites": ["suggestion_destination", "activites_visites", "formalites_visa"],
}
SUBS = [s for subs in TAXONOMY.values() for s in subs]
CAT_OF = {s: c for c, subs in TAXONOMY.items() for s in subs}
LANGS = ["fr", "en", "msa", "tn_ar", "tn_lat"]


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    return df[df["subcategory"].isin(SUBS)].reset_index(drop=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------- baseline
class TfidfModel:
    name = "tfidf"

    def fit(self, X_tr, y_tr, X_va, y_va, seed):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion, make_pipeline
        feats = FeatureUnion([
            ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1,
                                     token_pattern=r"<\w+>|\w+")),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        ])
        self.pipe = make_pipeline(feats, LogisticRegression(C=10, max_iter=3000, class_weight="balanced"))
        self.pipe.fit(X_tr, y_tr)
        self.n_params = sum(c.size for c in [self.pipe[-1].coef_, self.pipe[-1].intercept_])
        return self

    def predict(self, X):
        return list(self.pipe.predict(X))


class MiniLMModel:
    """Frozen multilingual encoder (same as module 2) + logistic regression on top. Not trained from scratch:
    it already maps "hotel", "otel" and "فندق" close together, which the char models must learn per language."""
    name = "minilm"
    MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    _encoder = None

    def _enc(self, texts):
        if MiniLMModel._encoder is None:
            from sentence_transformers import SentenceTransformer
            MiniLMModel._encoder = SentenceTransformer(self.MODEL, device="cpu")
        return MiniLMModel._encoder.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                           show_progress_bar=False)

    def fit(self, X_tr, y_tr, X_va, y_va, seed):
        from sklearn.linear_model import LogisticRegression
        E_tr, E_va = self._enc(X_tr), self._enc(X_va)
        best = None
        for C in (1.0, 10.0, 100.0):                     # chosen on val
            clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(E_tr, y_tr)
            f1 = f1_score(y_va, clf.predict(E_va), average="macro")
            if best is None or f1 > best[0]:
                best = (f1, clf)
        self.clf = best[1]
        self.n_params = self.clf.coef_.size + self.clf.intercept_.size   # trained part only (encoder frozen)
        return self

    def predict(self, X):
        return list(self.clf.predict(self._enc(X)))


class RoutedModel:
    """tfidf vs minilm per language. Needs .lang_tr (training languages) set before fit()."""
    name = "routed"
    EXPERTS = ("tfidf", "minilm")      # order = preference on ties (tfidf is ~10x cheaper)

    def fit(self, X_tr, y_tr, X_va, y_va, seed):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        self.lid = make_pipeline(
            TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 4), lowercase=True, sublinear_tf=True, min_df=2),
            LogisticRegression(max_iter=2000, C=10)).fit(X_tr, self.lang_tr)
        self.experts = {"tfidf": TfidfModel().fit(X_tr, y_tr, X_va, y_va, seed),
                        "minilm": MiniLMModel().fit(X_tr, y_tr, X_va, y_va, seed)}
        lang_va = self.lid.predict(X_va)
        preds = {k: np.array(m.predict(X_va)) for k, m in self.experts.items()}
        y_va = np.array(y_va)
        self.route, self.route_scores = {}, {}
        for lang in LANGS:
            idx = lang_va == lang
            accs = {k: float((preds[k][idx] == y_va[idx]).mean()) if idx.any() else 0.0 for k in self.EXPERTS}
            self.route[lang] = max(self.EXPERTS, key=lambda k: (accs[k], -self.EXPERTS.index(k)))
            self.route_scores[lang] = (int(idx.sum()), accs)
        self.n_params = (sum(m.n_params for m in self.experts.values())
                         + self.lid[-1].coef_.size + self.lid[-1].intercept_.size)
        return self

    def describe(self) -> str:
        lines = ["routing chosen on val (val accuracy per predicted language):"]
        for lang in LANGS:
            n, accs = self.route_scores[lang]
            lines.append(f"  {lang:7s} n={n:3d}  " + "  ".join(f"{k} {v:.3f}" for k, v in accs.items())
                         + f"  -> {self.route[lang]}")
        return "\n".join(lines)

    def predict(self, X):
        X = list(X)
        langs = self.lid.predict(X)
        out = [None] * len(X)
        for k, m in self.experts.items():
            idx = [i for i, l in enumerate(langs) if self.route.get(l, "tfidf") == k]
            if idx:
                for i, p in zip(idx, m.predict([X[i] for i in idx])):
                    out[i] = p
        return out


# ---------------------------------------------------------------- neural models (from scratch)
class NeuralModel:
    """Character-level CNN or BiLSTM. Imports torch lazily so the tfidf baseline runs without it."""

    def __init__(self, kind: str, max_len=128, epochs=60, patience=8, batch_size=32):
        self.name, self.kind = kind, kind
        self.max_len, self.epochs, self.patience, self.batch_size = max_len, epochs, patience, batch_size

    def _encode(self, texts):
        import torch
        ids = torch.zeros((len(texts), self.max_len), dtype=torch.long)
        for i, t in enumerate(texts):
            seq = [self.vocab.get(c, 1) for c in t[: self.max_len]]
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        return ids

    def _build(self, n_vocab, n_classes):
        import torch
        import torch.nn as nn

        class CharCNN(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(n_vocab, 48, padding_idx=0)
                self.convs = nn.ModuleList(nn.Conv1d(48, 128, k) for k in (3, 4, 5, 7))
                self.drop = nn.Dropout(0.5)
                self.fc = nn.Linear(128 * 4, n_classes)

            def forward(self, x):
                e = self.emb(x).transpose(1, 2)
                h = torch.cat([torch.relu(c(e)).max(dim=2).values for c in self.convs], dim=1)
                return self.fc(self.drop(h))

        class CharBiLSTM(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(n_vocab, 48, padding_idx=0)
                self.lstm = nn.LSTM(48, 128, batch_first=True, bidirectional=True)
                self.drop = nn.Dropout(0.5)
                self.fc = nn.Linear(256, n_classes)

            def forward(self, x):
                h, _ = self.lstm(self.emb(x))
                mask = (x != 0).unsqueeze(-1)
                h = h.masked_fill(~mask, -1e4).max(dim=1).values      # max-pool over real characters only
                return self.fc(self.drop(h))

        return CharCNN() if self.kind == "cnn" else CharBiLSTM()

    def fit(self, X_tr, y_tr, X_va, y_va, seed):
        import torch
        import torch.nn as nn
        set_seed(seed)
        self.vocab = {c: i + 2 for i, c in enumerate(sorted({c for t in X_tr for c in t}))}  # 0 pad, 1 unknown
        self.labels = SUBS
        lab = {l: i for i, l in enumerate(self.labels)}
        Xtr, Xva = self._encode(X_tr), self._encode(X_va)
        ytr = torch.tensor([lab[y] for y in y_tr])
        counts = torch.bincount(ytr, minlength=len(self.labels)).float().clamp(min=1)
        loss_fn = nn.CrossEntropyLoss(weight=counts.sum() / (len(counts) * counts))   # balanced classes
        self.model = self._build(len(self.vocab) + 2, len(self.labels))
        self.n_params = sum(p.numel() for p in self.model.parameters())
        opt = torch.optim.Adam(self.model.parameters(), lr=2e-3 if self.kind == "cnn" else 1e-3)
        best, best_state, bad = -1, None, 0
        for epoch in range(1, self.epochs + 1):
            self.model.train()
            perm = torch.randperm(len(Xtr))
            for i in range(0, len(Xtr), self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss_fn(self.model(Xtr[idx]), ytr[idx]).backward()
                opt.step()
            f1 = f1_score(y_va, self._predict_ids(Xva), average="macro")
            if f1 > best:
                best, bad = f1, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        self.epochs_run = epoch
        return self

    def _predict_ids(self, X):
        import torch
        self.model.eval()
        with torch.no_grad():
            out = torch.cat([self.model(X[i:i + 256]).argmax(1) for i in range(0, len(X), 256)])
        return [self.labels[i] for i in out.tolist()]

    def predict(self, texts):
        return self._predict_ids(self._encode(texts))


# ---------------------------------------------------------------- evaluation
def scores(df, pred) -> dict:
    cats_true, cats_pred = [CAT_OF[s] for s in df["subcategory"]], [CAT_OF[s] for s in pred]
    return {"sub_f1": f1_score(df["subcategory"], pred, average="macro", labels=SUBS, zero_division=0),
            "sub_acc": accuracy_score(df["subcategory"], pred),
            "cat_f1": f1_score(cats_true, cats_pred, average="macro", zero_division=0),
            "cat_acc": accuracy_score(cats_true, cats_pred)}


def detail(test: pd.DataFrame, pred) -> str:
    d = test.assign(pred=pred, ok=lambda x: x["pred"] == x["subcategory"])
    d["group"] = np.where(d["source"] == "form", "real users (form)",
                          np.where(d["source"] == "llm", "generated (llm)", "massive / madar"))
    by_group = d.groupby("group").apply(lambda g: pd.Series({
        "n": len(g), "sub acc %": round(100 * g["ok"].mean(), 1),
        "cat acc %": round(100 * (g["pred"].map(CAT_OF) == g["subcategory"].map(CAT_OF)).mean(), 1)}))
    by_lang = d.groupby("lang").apply(lambda g: pd.Series({
        "n": len(g), "sub acc %": round(100 * g["ok"].mean(), 1)})).reindex(LANGS)
    conf = (d[~d["ok"]].groupby(["subcategory", "pred"]).size().sort_values(ascending=False).head(10)
            .rename("count").reset_index())
    errs = d[(~d["ok"]) & (d["source"] == "form")][["text", "subcategory", "pred"]].head(15)
    return "\n".join(["by data group:", by_group.to_string(), "\nby language (subcategory accuracy):",
                      by_lang.to_string(), "\nmost frequent confusions (true -> predicted):",
                      conf.to_string(index=False) if len(conf) else "none",
                      f"\nerrors on real users (first 15 of {((~d['ok']) & (d['source'] == 'form')).sum()}):",
                      errs.to_string(index=False) if len(errs) else "none"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tfidf", "cnn", "bilstm", "minilm", "routed"], required=True)
    ap.add_argument("--mask", choices=["none", "entities"], default="none")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    args = ap.parse_args()
    seeds = [args.seeds[0]] if args.model in ("tfidf", "minilm", "routed") else args.seeds   # deterministic models

    train, val, test = (load(args.data_dir / f"{s}.csv") for s in ["train", "val", "test"])
    t0 = time.perf_counter()
    X = {name: [preprocess(t, args.mask) for t in df["text"]] for name, df in
         (("train", train), ("val", val), ("test", test))}
    prep_ms = (time.perf_counter() - t0) / sum(len(v) for v in X.values()) * 1000
    print(f"{len(train)} train / {len(val)} val / {len(test)} test | mask={args.mask} | e.g. {X['test'][0]!r}")

    runs, first_pred, model = [], None, None
    for seed in seeds:
        model = {"tfidf": TfidfModel, "minilm": MiniLMModel, "routed": RoutedModel}.get(
            args.model, lambda: NeuralModel(args.model))()
        model.lang_tr = list(train["lang"])
        t1 = time.perf_counter()
        model.fit(X["train"], list(train["subcategory"]), X["val"], list(val["subcategory"]), seed)
        train_s = time.perf_counter() - t1
        pred = model.predict(X["test"])
        form = test["source"] == "form"
        s, s_form = scores(test, pred), scores(test[form], [p for p, f in zip(pred, form) if f])
        runs.append({"seed": seed, **{f"test_{k}": v for k, v in s.items()},
                     **{f"form_{k}": v for k, v in s_form.items()}, "train_s": train_s,
                     "epochs": getattr(model, "epochs_run", "")})
        first_pred = first_pred or pred
        print(f"seed {seed}: test sub macro-F1 {s['sub_f1']:.3f} | real users sub acc {s_form['sub_acc']:.3f} "
              f"| {train_s:.1f} s")

    t2 = time.perf_counter()
    for q in test["text"].iloc[:100]:
        model.predict([preprocess(q, args.mask)])
    ms = (time.perf_counter() - t2) / 100 * 1000

    res = pd.DataFrame(runs)
    mean, std = res.mean(numeric_only=True), res.std(numeric_only=True).fillna(0)
    fmt = lambda k: f"{mean[k]:.3f} ± {std[k]:.3f}" if len(res) > 1 else f"{mean[k]:.3f}"
    report = "\n".join([
        f"===== {args.model} | mask={args.mask} | {len(seeds)} seed(s) | {model.n_params:,} parameters | "
        f"{ms:.2f} ms/query incl. preprocessing ({prep_ms:.2f} ms) =====",
        f"ALL TEST ({len(test)}):  subcategory macro-F1 {fmt('test_sub_f1')} | acc {fmt('test_sub_acc')} || "
        f"category macro-F1 {fmt('test_cat_f1')} | acc {fmt('test_cat_acc')}",
        f"REAL USERS ({int(form.sum())}): subcategory acc {fmt('form_sub_acc')} | category acc {fmt('form_cat_acc')}",
        *([model.describe()] if hasattr(model, "describe") else []),
        "\nper seed:", res.round(3).to_string(index=False),
        f"\n--- details (seed {seeds[0]}) ---", detail(test, first_pred)])
    out = Path("reports") / f"category_{args.model}_{args.mask}.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print("\n" + report)

    summary = Path("reports/category_summary.csv")
    new = not summary.exists()
    with summary.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["model", "mask", "seeds", "params", "ms_per_query", "test_sub_f1", "test_sub_f1_std",
                        "test_cat_f1", "form_sub_acc", "form_sub_acc_std", "form_cat_acc"])
        w.writerow([args.model, args.mask, len(seeds), model.n_params, round(ms, 2),
                    round(mean["test_sub_f1"], 3), round(std["test_sub_f1"], 3), round(mean["test_cat_f1"], 3),
                    round(mean["form_sub_acc"], 3), round(std["form_sub_acc"], 3), round(mean["form_cat_acc"], 3)])


if __name__ == "__main__":
    main()
