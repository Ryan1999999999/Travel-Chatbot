"""Inter-annotator agreement, step 2: Cohen's kappa between the main annotation and a second annotator.

    python scripts/iaa_kappa.py data/iaa/iaa_annotator2.xlsx      (or the .csv)

Three levels: subcategory (15 intents + hors_voyage), category (5 + hors_voyage), travel vs not travel.
Kappa corrects the raw agreement for the agreement expected by chance. Usual reading (Landis & Koch 1977):
< 0.20 slight, 0.21-0.40 fair, 0.41-0.60 moderate, 0.61-0.80 substantial, > 0.80 almost perfect.
Caveat ("kappa paradox"): when one class dominates (travel vs not: ~95 % travel), kappa can be low even with a very
high raw agreement; report both numbers.
Outputs: reports/iaa_summary.txt (numbers only) and reports/iaa_disagreements.csv (sentences: not in Git).
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import cohen_kappa_score

SHEET = Path("data/interim/annotation_sheet_v2.csv")
KEY = Path("data/iaa/iaa_key.csv")
CAT_OF = {"vols": "transport", "train_bus_louage": "transport", "voiture_taxi": "transport",
          "recherche_hotel": "hebergement", "prix_disponibilite": "hebergement", "services_equipements": "hebergement",
          "meteo_prevision": "meteo_saison", "meilleure_periode": "meteo_saison", "climat_general": "meteo_saison",
          "taux_change": "budget_change", "cout_estime": "budget_change", "paiement_budget": "budget_change",
          "suggestion_destination": "destinations_activites", "activites_visites": "destinations_activites",
          "formalites_visa": "destinations_activites", "hors_voyage": "hors_voyage"}


def level(k: float) -> str:
    if k != k:                                       # NaN: a single class on both sides
        return "not defined: one class only"
    return ("slight" if k <= .2 else "fair" if k <= .4 else "moderate" if k <= .6 else "substantial" if k <= .8
            else "almost perfect")


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/iaa/iaa_annotator2.xlsx")
    a2 = (pd.read_excel(path, sheet_name="annotate", dtype=str) if path.suffix == ".xlsx"
          else pd.read_csv(path, encoding="utf-8-sig", dtype=str)).fillna("")
    a2["label"] = a2["label"].str.strip()
    key = pd.read_csv(KEY, encoding="utf-8-sig", dtype=str)
    sheet = pd.read_csv(SHEET, encoding="utf-8-sig", dtype=str, keep_default_na=False).set_index("id")
    d = a2.merge(key, on="item")
    d["a1"] = sheet.loc[d["id"], "subcategory"].values
    d["source"] = sheet.loc[d["id"], "source"].str.split("_").str[0].values
    d["lang"] = sheet.loc[d["id"], "lang"].values
    empty, bad = d["label"] == "", ~d["label"].isin(CAT_OF) & (d["label"] != "")
    if bad.any():
        sys.exit(f"unknown labels in {path}: {sorted(set(d.loc[bad, 'label']))}")
    if empty.any():
        print(f"warning: {empty.sum()} items without a label are left out")
    d = d[~empty]

    def block(x: pd.DataFrame, name: str) -> list[str]:
        out = [f"{name} (n={len(x)}):"]
        for lev, f in (("subcategory", lambda s: s), ("category", CAT_OF.get),
                       ("travel vs not", lambda s: s != "hors_voyage")):
            y1, y2 = x["a1"].map(f), x["label"].map(f)
            k = cohen_kappa_score(y1, y2) if len(set(y1) | set(y2)) > 1 else float("nan")
            out.append(f"  {lev:14s} raw agreement {100 * (y1 == y2).mean():5.1f} % | Cohen's kappa {k:.3f} ({level(k)})")
        return out

    lines = [f"Inter-annotator agreement: main annotation vs second annotator ({path.name})", ""]
    lines += block(d, "ALL")
    for src, g in d.groupby("source"):
        lines += block(g, f"source = {src}")
    conf = d[d["a1"] != d["label"]].groupby(["a1", "label"]).size().sort_values(ascending=False).head(10)
    lines += ["", "most frequent disagreements (main -> second):", conf.to_string()]
    text = "\n".join(lines)
    print(text)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/iaa_summary.txt").write_text(text, encoding="utf-8")
    d[d["a1"] != d["label"]][["item", "id", "source", "lang", "sentence", "a1", "label", "comment"]].to_csv(
        "reports/iaa_disagreements.csv", index=False, encoding="utf-8-sig")
    print("\ndisagreements -> reports/iaa_disagreements.csv (contains sentences: keep it out of Git)")


if __name__ == "__main__":
    main()
