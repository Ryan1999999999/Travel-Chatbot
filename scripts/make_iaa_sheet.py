"""Inter-annotator agreement, step 1: a blind annotation file for a second annotator.

150 sentences (one per group, so no two translations of the same sentence), stratified by source:
    50 real form answers, 40 MADAR, 30 MASSIVE, 30 LLM-generated
The second annotator sees ONLY the sentence (no current label, no language, no source) and picks one label among
the 15 intents + hors_voyage, with the same written guide as the main annotation.

    python scripts/make_iaa_sheet.py
    -> data/iaa/iaa_annotator2.xlsx  (to send PRIVATELY: it contains MADAR sentences; dropdown lists in Excel)
       data/iaa/iaa_key.csv          (item number -> row id; keep it, do not send it)
Then: python scripts/iaa_kappa.py data/iaa/iaa_annotator2.xlsx
"""
import random
from pathlib import Path

import pandas as pd

SHEET = Path("data/interim/annotation_sheet_v2.csv")
OUT = Path("data/iaa")
PER_SOURCE = {"form": 50, "madar": 40, "massive": 30, "llm": 30}
TAXONOMY = [
    ("transport", "vols", "flights, airports, flight times, check-in, luggage"),
    ("transport", "train_bus_louage", "trains, buses (\"car\" in Tunisian), louages, metro, getting from one city to another by land"),
    ("transport", "voiture_taxi", "taxis, car rental, transfers, driving"),
    ("hebergement", "recherche_hotel", "finding or recommending a hotel / accommodation"),
    ("hebergement", "prix_disponibilite", "price per night, availability, booking or cancelling a room"),
    ("hebergement", "services_equipements", "what a hotel offers: pool, wifi, meals, board, view, parking"),
    ("meteo_saison", "meteo_prevision", "weather forecast for given days (today, tomorrow, next week)"),
    ("meteo_saison", "meilleure_periode", "WHEN to go: best time / season / month to visit a place"),
    ("meteo_saison", "climat_general", "WHAT the usual climate of a place is (temperatures, rain), no precise date"),
    ("budget_change", "taux_change", "exchange rates, converting money, where to change money"),
    ("budget_change", "cout_estime", "how much a trip or a stay costs, budget needed"),
    ("budget_change", "paiement_budget", "how to pay: payment methods, cards / cash, instalments, deposits"),
    ("destinations_activites", "suggestion_destination", "WHERE to go: recommending a destination or a kind of trip"),
    ("destinations_activites", "activites_visites", "WHAT to do in a place: sights, excursions, entry fees, where to eat"),
    ("destinations_activites", "formalites_visa", "visas, passports, customs, documents, entry rules"),
    ("hors_voyage", "hors_voyage", "not something a traveller would ask a travel agency: small talk, personal remarks, "
                                   "requests to hotel staff (\"bring me breakfast\"), other topics (health, shopping, car repair...)"),
]
RULES = [
    "Choose ONE label per sentence, the one that best describes what the person wants to know or do.",
    "Judge the sentence alone, as if it were sent to the chatbot of a Tunisian travel agency.",
    "A sentence said by an employee (\"Your passport is no longer valid\") keeps the label of its topic.",
    "If two labels seem possible, choose the main one and write the other one in the comment column.",
    "Do not look anything up and do not ask the main annotator: the goal is an independent judgement.",
]


def main() -> None:
    sheet = pd.read_csv(SHEET, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    sheet["src"] = sheet["source"].str.split("_").str[0]
    rng = random.Random(7)
    picked = []
    for src, n in PER_SOURCE.items():
        groups = sorted(sheet.loc[sheet["src"] == src, "group_id"].unique())
        if src == "form":       # a form group = one respondent: sample sentences, not respondents
            ids = sorted(sheet.loc[sheet["src"] == "form", "id"])
            picked += rng.sample(ids, min(n, len(ids)))
            continue
        for g in rng.sample(groups, min(n, len(groups))):
            picked.append(rng.choice(sorted(sheet.loc[sheet["group_id"] == g, "id"])))
    rng.shuffle(picked)
    rows = sheet.set_index("id").loc[picked].reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"item": range(1, len(rows) + 1), "id": rows["id"]}).to_csv(OUT / "iaa_key.csv", index=False,
                                                                             encoding="utf-8-sig")
    blind = pd.DataFrame({"item": range(1, len(rows) + 1), "sentence": rows["text"], "label": "", "comment": ""})
    labels = [t[1] for t in TAXONOMY]
    try:
        from openpyxl.worksheet.datavalidation import DataValidation
        path = OUT / "iaa_annotator2.xlsx"
        with pd.ExcelWriter(path, engine="openpyxl") as xw:
            blind.to_excel(xw, sheet_name="annotate", index=False)
            pd.DataFrame(TAXONOMY, columns=["category", "label", "meaning"]).to_excel(xw, sheet_name="guide",
                                                                                     index=False, startrow=0)
            g = xw.sheets["guide"]
            for i, rule in enumerate(RULES):
                g.cell(row=len(TAXONOMY) + 3 + i, column=1, value=rule)
            ws = xw.sheets["annotate"]
            dv = DataValidation(type="list", formula1='"' + ",".join(labels) + '"', allow_blank=True)
            ws.add_data_validation(dv)
            dv.add(f"C2:C{len(blind) + 1}")
            ws.column_dimensions["B"].width = 80
            ws.column_dimensions["C"].width = 26
            ws.column_dimensions["D"].width = 40
            g.column_dimensions["B"].width = 26
            g.column_dimensions["C"].width = 100
    except ImportError:
        path = OUT / "iaa_annotator2.csv"
        blind.to_csv(path, index=False, encoding="utf-8-sig")
        guide = OUT / "iaa_guide.txt"
        guide.write_text("\n".join([f"{lab:24s} {mean}" for _, lab, mean in TAXONOMY] + [""] + RULES),
                         encoding="utf-8")
        print(f"(openpyxl not installed: CSV + {guide} instead of an Excel file with dropdowns)")
    by = rows["src"].value_counts().to_dict()
    print(f"{len(rows)} sentences {by} -> {path} (send it privately) | key -> {OUT / 'iaa_key.csv'} (keep it)")


if __name__ == "__main__":
    main()
