"""Summarize what the Streamlit app logged in data/feedback.db: usage, 👍/👎 per language and per intent,
filter decisions, latency. Also exports the 👎 answers to reports/feedback_negative.csv for error analysis.

    python scripts/feedback_report.py
"""
import sqlite3
from pathlib import Path

import pandas as pd

DB = Path("data/feedback.db")


def main() -> None:
    if not DB.exists():
        raise SystemExit("data/feedback.db not found: use the app first (python -m streamlit run app.py)")
    with sqlite3.connect(DB) as con:
        df = pd.read_sql_query("SELECT * FROM turns", con)
    rated = df[df["rating"].notna()]
    lines = [f"{len(df)} turns in {df['session'].nunique()} conversations | {len(rated)} rated "
             f"({100 * len(rated) / max(len(df), 1):.0f} %)"]
    if len(rated):
        lines.append(f"satisfaction: {100 * (rated['rating'] == 1).mean():.1f} % 👍 over {len(rated)} rated answers")

    def by(col):
        g = df.groupby(col).agg(turns=("id", "size"), rated=("rating", "count"),
                                thumbs_up_pct=("rating", lambda r: round(100 * (r == 1).sum() / r.count(), 1)
                                               if r.count() else None),
                                median_ms=("total_ms", "median"))
        return g.sort_values("turns", ascending=False).to_string()

    lines += ["", "by language:", by("lang"), "", "by subcategory (travel queries):", by("subcategory"),
              "", "filter decisions:",
              df.groupby(["filter_by", "is_travel"]).size().to_string(), "",
              "latency (ms): " + df["total_ms"].describe(percentiles=[0.5, 0.9]).round(0).to_string().replace("\n", " | ")]
    neg = rated[rated["rating"] == -1][["ts", "query", "lang", "subcategory", "answer", "comment"]]
    Path("reports").mkdir(exist_ok=True)
    neg.to_csv("reports/feedback_negative.csv", index=False, encoding="utf-8-sig")
    lines.append(f"\n{len(neg)} negative answers exported to reports/feedback_negative.csv")
    text = "\n".join(lines)
    Path("reports/feedback_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
