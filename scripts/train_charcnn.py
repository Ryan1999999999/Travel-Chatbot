"""Module 1 - language/dialect identification with a character-level CNN trained from scratch.

Characters -> learned embeddings -> parallel 1D convolutions (widths 2-5) -> max-pooling over time
-> dropout -> linear layer -> 5 languages. No pretrained weights.

Usage:
    python scripts/train_charcnn.py --data-dir data/processed
Outputs:
    models/charcnn_langid.pt          (best weights + vocabulary + config)
    reports/langid_charcnn.txt        (metrics, confusion matrix, errors - same format as the baseline)
"""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

LANGS = ["fr", "en", "msa", "tn_ar", "tn_lat"]
PAD, UNK = 0, 1


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def build_vocab(texts) -> dict:
    chars = sorted({c for t in texts for c in t.lower()})
    return {c: i + 2 for i, c in enumerate(chars)}  # 0 = PAD, 1 = UNK (unseen character)


def encode(texts, vocab: dict, max_len: int) -> torch.Tensor:
    ids = torch.full((len(texts), max_len), PAD, dtype=torch.long)
    for i, t in enumerate(texts):
        seq = [vocab.get(c, UNK) for c in t.lower()[:max_len]]
        ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
    return ids


class CharCNN(nn.Module):
    def __init__(self, vocab_size: int, n_classes: int, emb_dim=32, n_filters=64, widths=(2, 3, 4, 5), dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(emb_dim, n_filters, kernel_size=w) for w in widths)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(n_filters * len(widths), n_classes)

    def forward(self, x):                      # x: (batch, max_len)
        e = self.emb(x).transpose(1, 2)        # (batch, emb_dim, max_len)
        pooled = [torch.relu(conv(e)).max(dim=2).values for conv in self.convs]  # each (batch, n_filters)
        return self.fc(self.dropout(torch.cat(pooled, dim=1)))                    # (batch, n_classes)


@torch.no_grad()
def predict(model, X: torch.Tensor, device, batch_size=256) -> np.ndarray:
    model.eval()
    out = [model(X[i:i + batch_size].to(device)).argmax(1).cpu() for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy()


def report_block(name, df, pred_labels, ms_per_query) -> str:
    labels = [l for l in LANGS if l in set(df["lang"]) | set(pred_labels)]
    cm = pd.DataFrame(confusion_matrix(df["lang"], pred_labels, labels=labels),
                      index=[f"true_{l}" for l in labels], columns=[f"pred_{l}" for l in labels])
    errors = df.assign(pred=pred_labels).query("lang != pred")[["text", "lang", "pred", "source"]]
    return "\n".join([
        f"===== {name} ({len(df)} queries) =====",
        f"accuracy: {accuracy_score(df['lang'], pred_labels):.3f}   |   "
        f"macro-F1: {f1_score(df['lang'], pred_labels, average='macro'):.3f}   |   {ms_per_query:.3f} ms per query (one at a time, CPU)",
        classification_report(df["lang"], pred_labels, labels=labels, digits=3, zero_division=0),
        "confusion matrix:", cm.to_string(),
        f"\nerrors ({len(errors)}):", errors.to_string(index=False) if len(errors) else "none", "",
    ])


def latency_ms(model, X: torch.Tensor, n=200) -> float:
    """Average time to classify ONE query on CPU, as the chatbot will do."""
    model_cpu = model.to("cpu").eval()
    n = min(n, len(X))
    with torch.no_grad():
        t0 = time.perf_counter()
        for i in range(n):
            model_cpu(X[i:i + 1])
    return (time.perf_counter() - t0) / n * 1000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--model-out", type=Path, default=Path("models/charcnn_langid.pt"))
    ap.add_argument("--report", type=Path, default=Path("reports/langid_charcnn.txt"))
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--patience", type=int, default=6, help="stop after N epochs without val improvement")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train, val, test = (load(args.data_dir / f"{s}.csv") for s in ["train", "val", "test"])
    vocab = build_vocab(train["text"])
    lab2id = {l: i for i, l in enumerate(LANGS)}
    Xtr, Xva, Xte = (encode(d["text"].tolist(), vocab, args.max_len) for d in (train, val, test))
    ytr = torch.tensor(train["lang"].map(lab2id).values)

    model = CharCNN(len(vocab) + 2, len(LANGS)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.CrossEntropyLoss()
    print(f"vocab: {len(vocab)} characters | parameters: {n_params:,} | device: {device}")

    best_f1, best_state, bad_epochs, t_start = -1.0, None, 0, time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm, total = torch.randperm(len(Xtr)), 0.0
        for i in range(0, len(Xtr), args.batch_size):
            idx = perm[i:i + args.batch_size]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx].to(device)), ytr[idx].to(device))
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        val_pred = [LANGS[i] for i in predict(model, Xva, device)]
        val_f1 = f1_score(val["lang"], val_pred, average="macro")
        print(f"epoch {epoch:2d} | train loss {total / len(Xtr):.4f} | val macro-F1 {val_f1:.4f}")
        if val_f1 > best_f1:
            best_f1, bad_epochs = val_f1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping: no improvement for {args.patience} epochs")
                break
    train_s = time.perf_counter() - t_start

    model.load_state_dict(best_state)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "vocab": vocab, "langs": LANGS, "max_len": args.max_len}, args.model_out)
    size_mb = args.model_out.stat().st_size / 1e6

    blocks = []
    for name, df, X in (("VAL", val, Xva), ("TEST", test, Xte)):
        pred = [LANGS[i] for i in predict(model, X, device)]
        blocks.append(report_block(name, df, pred, latency_ms(model, X)))
        model.to(device)
    header = (f"char-CNN from scratch | {n_params:,} parameters | {size_mb:.2f} MB on disk | "
              f"trained in {train_s:.1f} s on {len(train)} queries ({device}) | best val macro-F1 {best_f1:.3f}\n")
    report = "\n".join([header] + blocks)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
