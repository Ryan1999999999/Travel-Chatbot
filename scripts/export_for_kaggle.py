"""Export the splits for the XLM-R notebook (Kaggle / Colab GPU), with the place/date masking already applied.

The notebook then needs nothing from this repository: the masked text (module 4 -> "<loc>", "<date>") is computed
here with src/textprep.py, exactly as for the other models.

    python scripts/export_for_kaggle.py
    -> data/processed/kaggle/{train,val,test}.csv  (id, text, text_masked, lang, category, subcategory, source)
       data/processed/kaggle.zip                   (to upload as a PRIVATE Kaggle dataset: MADAR licence)
"""
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.textprep import preprocess  # noqa: E402

COLS = ["id", "text", "text_masked", "lang", "category", "subcategory", "source", "group_id"]


def main() -> None:
    src, out = Path("data/processed"), Path("data/processed/kaggle")
    out.mkdir(parents=True, exist_ok=True)
    for split in ["train", "val", "test"]:
        df = pd.read_csv(src / f"{split}.csv", encoding="utf-8-sig", dtype=str, keep_default_na=False)
        df["text_masked"] = [preprocess(t, "entities") for t in df["text"]]
        df[COLS].to_csv(out / f"{split}.csv", index=False, encoding="utf-8")
        print(f"{split}: {len(df)} rows ({(df['source'] == 'form').sum()} real form answers)")
    shutil.make_archive(str(out), "zip", out)
    print(f"-> {out}.zip : upload it to Kaggle as a PRIVATE dataset named travel-chatbot-splits")


if __name__ == "__main__":
    main()
