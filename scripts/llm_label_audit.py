"""Full label audit: an LLM re-labels EVERY non-form row (one sentence per group), a human reviews only the
disagreements, and the accepted decisions become label fixes.

Why: the labels of MADAR (keyword rules), MASSIVE (intent mapping) and LLM-generated rows were never checked one by
one, and earlier fixes were made only where the models failed (biased). Here every group is checked by the same
procedure, whatever the models predict.

What is audited
    annotation sheet   every non-form travel group (MADAR translations, MASSIVE fr/en/ar, LLM parallel rows
                       share a group_id: one representative sentence is shown, preferring en > fr > msa > tn_lat >
                       tn_ar, and a decision applies to the whole group)
    ood_madar.csv      every MADAR group used as a NON-travel example for module 2 ("not matched by the keyword
                       rules" does not mean "not travel")
The LLM answers one of the 15 intents, OTHER (not a traveller's request) or AGENT (a sentence said BY an employee to
a traveller: receptionist, driver, officer...).

Steps (from the project root)
    1  python scripts/llm_label_audit.py                       # LLM pass, cached: rerun to resume after a 429
    2  open reports/label_audit_review.csv, fill "decision" for every row:
           keep                     the current label is right
           <one of the 15 intents>  relabel the whole group
           hors_voyage              not travel: the group leaves the travel data (sheet rows only)
           drop                     an ood_madar group that IS travel: removed from the non-travel examples
       (the "llm" column is a suggestion, not the answer: AGENT sentences are a policy choice, see the report)
    3  python scripts/llm_label_audit.py --apply               # -> label_fixes.csv + ood_madar.csv keep=0
    4  python scripts/apply_label_fixes.py                     # writes the fixes to the sheet and the splits
Outputs: reports/label_audit_review.csv and the cache contain dataset sentences (MADAR licence: not in Git);
reports/label_audit_summary.txt holds only numbers.
"""
import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.llm import (CATEGORY_LABELS, CATEGORY_PROMPT, KEY_VARS, _call_gemini,  # noqa: E402
                     _call_openai_compatible, load_env)

SHEET = Path("data/interim/annotation_sheet_v2.csv")
OOD_MADAR = Path("data/interim/ood_madar.csv")
FIXES = Path("data/interim/label_fixes.csv")
REVIEW = Path("reports/label_audit_review.csv")
CACHE = Path("reports/label_audit_cache.csv")
SUMMARY = Path("reports/label_audit_summary.txt")
LANG_PREF = ["en", "fr", "msa", "tn_lat", "tn_ar"]
AUDIT_PROMPT = CATEGORY_PROMPT.rsplit("Reply with", 1)[0] + """Two other answers are possible:
OTHER   not a request a traveller would send to a travel agency (small talk, other topics, a statement,
        a story, shopping, health, phones, banking...)
AGENT   a sentence said BY an employee (receptionist, travel agent, driver, officer, waiter) TO a traveller,
        e.g. "Where would you like to go?", "May I see your passport?"
Reply with exactly one word: the intent name, OTHER or AGENT."""
LABELS = CATEGORY_LABELS + ["OTHER", "AGENT"]
CAT_LABELS = set(CATEGORY_LABELS)
TAXONOMY = {"transport": ["vols", "train_bus_louage", "voiture_taxi"],
            "hebergement": ["recherche_hotel", "prix_disponibilite", "services_equipements"],
            "meteo_saison": ["meteo_prevision", "meilleure_periode", "climat_general"],
            "budget_change": ["taux_change", "cout_estime", "paiement_budget"],
            "destinations_activites": ["suggestion_destination", "activites_visites", "formalites_visa"]}


def read(p: Path) -> pd.DataFrame:
    """Comma or semicolon CSV (Excel with French regional settings saves with ';')."""
    with open(p, encoding="utf-8-sig") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(p, sep=sep, encoding="utf-8-sig", dtype=str, keep_default_na=False)


def ask(text: str, provider: str, model: str, env: dict) -> tuple[str | None, str]:
    key = env.get(KEY_VARS[provider], "")
    if not key:
        return None, f"{KEY_VARS[provider]} missing in .env"
    try:
        if provider == "gemini":
            raw, _ = _call_gemini(model, key, AUDIT_PROMPT, f"MESSAGE: {text}", 200, 0.0)
        else:
            raw, _ = _call_openai_compatible(provider, model, key, AUDIT_PROMPT, f"MESSAGE: {text}", 200, 0.0)
    except Exception as e:  # HTTPError included
        detail = e.read().decode("utf-8", "replace")[:600] if hasattr(e, "read") else ""
        return None, f"{e} {detail}"
    found = [l for l in LABELS if re.search(rf"\b{l}\b", raw)]
    return (min(found, key=raw.index) if found else "?"), ""


def wait_hint(err: str) -> float | None:
    """Seconds Groq asks to wait ("Please try again in 1m16.4s"), None if absent."""
    m = re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)?s?", err)
    if not m or not any(m.groups()):
        return None
    h, mi, sec = m.groups()
    return int(h or 0) * 3600 + int(mi or 0) * 60 + float(sec or 0)


def items() -> pd.DataFrame:
    """One row per group to audit: representative text, all ids, current label."""
    sheet = read(SHEET)
    sheet = sheet[sheet["source"] != "form"]
    rows = []
    for gid, g in sheet.groupby("group_id"):
        g = g.assign(_r=g["lang"].map({l: i for i, l in enumerate(LANG_PREF)}).fillna(9)).sort_values("_r")
        labels = g["subcategory"].unique()
        rows.append({"kind": "sheet", "group_id": gid, "ids": ";".join(g["id"]), "n_rows": len(g),
                     "source": g["source"].iloc[0].split("_")[0], "lang": g["lang"].iloc[0],
                     "text": g["text"].iloc[0], "current": labels[0] if len(labels) == 1 else "MIXED:" + "|".join(labels)})
    if OOD_MADAR.exists():
        ood = read(OOD_MADAR)
        ood = ood[ood.get("keep", "1").astype(str).str.strip() != "0"]
        travel_sids = {g.split("_")[-1] for g in sheet.loc[sheet["source"].str.startswith("madar"), "group_id"]}
        for gid, g in ood.groupby("group_id"):
            g = g.assign(_r=g["lang"].map({l: i for i, l in enumerate(LANG_PREF)}).fillna(9)).sort_values("_r")
            also = gid.split("_")[-1] in travel_sids
            rows.append({"kind": "ood_madar", "group_id": gid, "ids": ";".join(g["id"]), "n_rows": len(g),
                         "source": "madar_ood", "lang": g["lang"].iloc[0], "text": g["text"].iloc[0],
                         "current": "hors_voyage", "note": "ALSO A TRAVEL ROW IN THE SHEET -> drop" if also else ""})
    return pd.DataFrame(rows)


def run(args) -> None:
    todo_items = items()
    cache = read(CACHE) if CACHE.exists() else pd.DataFrame(columns=["model", "text", "label"])
    done = {(m, t): l for m, t, l in zip(cache["model"], cache["text"], cache["label"])}
    key = f"{args.provider}:{args.model}"
    todo = [t for t in dict.fromkeys(todo_items["text"]) if (key, t) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo_items)} groups to audit ({(todo_items.kind == 'sheet').sum()} travel groups, "
          f"{(todo_items.kind == 'ood_madar').sum()} ood_madar groups) | {len(todo)} LLM calls to make "
          f"(~{len(todo) * (args.sleep + 1) / 60:.0f} min)")
    env, errors = load_env(), 0
    for i, text in enumerate(todo, 1):
        label, err = ask(text, args.provider, args.model, env)
        if err:
            errors += 1                              # consecutive errors (reset after a success)
            if "tokens per day" in err or "requests per day" in err:
                m = re.search(r"Limit (\d+), Used (\d+), Requested (\d+)", err)
                print(f"\nDAILY QUOTA of {args.provider}:{args.model} reached"
                      + (f" (limit {m.group(1)}, used {m.group(2)}, {m.group(3)} per call)" if m else "")
                      + ". It frees up over a rolling 24 h window: rerun this command later (cached answers kept).")
                break
            print(f"  error: {err[:300]}")
            if "429" in err:
                time.sleep(min(wait_hint(err) or 30, 120) + 1)   # wait what the server asks (max 2 min)
            if errors >= 10:
                print("10 errors in a row: stopping. Answers so far are cached, rerun later (or with another --model)")
                break
            continue
        errors = 0
        done[(key, text)] = label
        if i % 25 == 0 or i == len(todo):
            pd.DataFrame([{"model": m, "text": t, "label": l} for (m, t), l in done.items()]).to_csv(
                CACHE, index=False, encoding="utf-8-sig")
            print(f"  {i}/{len(todo)}")
        time.sleep(args.sleep)
    pd.DataFrame([{"model": m, "text": t, "label": l} for (m, t), l in done.items()]).to_csv(
        CACHE, index=False, encoding="utf-8-sig")

    it = todo_items.assign(llm=[done.get((key, t), "") for t in todo_items["text"]])
    answered = it[it["llm"] != ""]
    if len(answered) < len(it):
        print(f"{len(it) - len(answered)} groups still without an LLM answer: rerun to complete the audit")
    agree = (answered["llm"] == answered["current"]) | (                # "not travel" answers agree with
        (answered["current"] == "hors_voyage") & answered["llm"].isin(["OTHER", "AGENT"]))   # hors_voyage
    agree_ood = (answered["kind"] == "ood_madar") & answered["llm"].isin(["OTHER", "AGENT"])
    flagged = answered.get("note", pd.Series("", index=answered.index)).fillna("").str.startswith("ALSO")
    answered = answered.assign(agree=(agree | agree_ood) & ~flagged)     # flagged ood groups are always reviewed

    lines = [f"Label audit | LLM {key} | {len(answered)}/{len(it)} groups answered", "",
             "agreement LLM vs current label, per source (groups):"]
    for src, g in answered.groupby("source"):
        lines.append(f"  {src:10s} {len(g):4d} groups | agree {100 * g['agree'].mean():5.1f} % | "
                     f"LLM says OTHER {100 * (g['llm'] == 'OTHER').mean():4.1f} % | "
                     f"AGENT {100 * (g['llm'] == 'AGENT').mean():4.1f} %")
    lines.append(f"\nto review: {(~answered['agree']).sum()} groups -> {REVIEW}")
    text = "\n".join(lines)
    print("\n" + text)
    SUMMARY.write_text(text, encoding="utf-8")

    review = answered[~answered["agree"]].copy()
    if REVIEW.exists():                              # keep decisions already typed in an earlier review file
        old = read(REVIEW).set_index("group_id")
        review["decision"] = [old.at[g, "decision"] if g in old.index else "" for g in review["group_id"]]
    else:
        review["decision"] = ""
    if "note" not in review:
        review["note"] = ""
    cols = ["kind", "source", "group_id", "n_rows", "lang", "text", "current", "llm", "decision", "note", "ids"]
    # ';' so that Excel with French regional settings opens it in columns (read() accepts both)
    review.sort_values(["kind", "current", "llm"])[cols].to_csv(REVIEW, index=False, sep=";", encoding="utf-8-sig")


def apply() -> None:
    rev = read(REVIEW)
    rev["decision"] = rev["decision"].str.strip()
    empty = (rev["decision"] == "").sum()
    if empty:
        print(f"warning: {empty} rows of {REVIEW} have no decision yet (they are skipped)")
    valid = set(CATEGORY_LABELS) | {"keep", "hors_voyage", "drop"}
    bad = rev[(rev["decision"] != "") & ~rev["decision"].isin(valid)]
    if len(bad):
        sys.exit(f"unknown decisions: {sorted(set(bad['decision']))} (allowed: keep, hors_voyage, drop, 15 intents)")

    fixes = read(FIXES) if FIXES.exists() else pd.DataFrame(columns=["id", "old_subcategory", "new_subcategory",
                                                                      "reason"])
    known = set(zip(fixes["id"], fixes["new_subcategory"]))
    new_rows, n_groups = [], 0
    for _, r in rev[(rev.kind == "sheet") & ~rev["decision"].isin(["", "keep", "drop"])].iterrows():
        n_groups += 1
        for rid in r["ids"].split(";"):
            if (rid, r["decision"]) not in known:
                new_rows.append({"id": rid, "old_subcategory": r["current"], "new_subcategory": r["decision"],
                                 "reason": f"label audit (LLM said {r['llm']})"})
    if new_rows:
        fixes = pd.concat([fixes, pd.DataFrame(new_rows)], ignore_index=True)
        fixes.to_csv(FIXES, index=False, encoding="utf-8-sig")
    print(f"sheet: {n_groups} groups changed -> {len(new_rows)} rows added to {FIXES}")

    drop = rev[(rev.kind == "ood_madar") & (rev["decision"] == "drop")]["group_id"]
    if len(drop) and OOD_MADAR.exists():
        ood = read(OOD_MADAR)
        backup = OOD_MADAR.with_name(OOD_MADAR.stem + ".before_audit.csv")
        if not backup.exists():
            ood.to_csv(backup, index=False, encoding="utf-8-sig")
        hit = ood["group_id"].isin(set(drop))
        ood.loc[hit, "keep"] = "0"
        ood.to_csv(OOD_MADAR, index=False, encoding="utf-8-sig")
        print(f"ood_madar: {hit.sum()} rows ({len(drop)} groups) set keep=0 (backup {backup.name})")
    print("next: python scripts/apply_label_fixes.py")


def agreement(args) -> None:
    """LLM vs FINAL labels (after --apply and apply_label_fixes.py): Cohen's kappa per source.
    Not an independent inter-annotator agreement: part of the final labels were decided with the LLM's
    suggestion in view (the disagreements were reviewed). Read it as the share of labels an LLM would
    reproduce, next to the 'before review' agreement of label_audit_summary.txt."""
    from sklearn.metrics import cohen_kappa_score
    cache = read(CACHE)
    key = f"{args.provider}:{args.model}"
    llm = {t: l for m, t, l in zip(cache["model"], cache["text"], cache["label"]) if m == key}
    it = items()
    it = it.assign(llm=it["text"].map(llm)).dropna(subset=["llm"])
    it = it[(it["kind"] == "sheet") & ~it["current"].str.startswith("MIXED")]
    n_agent = (it["llm"] == "AGENT").sum()
    it = it[it["llm"] != "AGENT"]                       # AGENT = who speaks, not an intent: left out
    it = it.assign(llm=it["llm"].replace({"OTHER": "hors_voyage"}))
    cat = lambda s: s if s == "hors_voyage" else next(c for c, subs in TAXONOMY.items() if s in subs)
    lines = [f"LLM ({key}) vs FINAL labels, one sentence per group ({n_agent} AGENT answers left out)",
             "not independent: the reviewed disagreements were decided with the LLM suggestion in view", ""]
    for name, g in [("ALL", it)] + list(it.groupby("source")):
        ok = g[g["llm"].isin(list(CAT_LABELS) + ["hors_voyage"])]
        k_sub = cohen_kappa_score(ok["current"], ok["llm"])
        k_cat = cohen_kappa_score(ok["current"].map(cat), ok["llm"].map(cat))
        lines.append(f"  {name:8s} {len(ok):4d} groups | subcategory: agree {100 * (ok['current'] == ok['llm']).mean():5.1f} %"
                     f", kappa {k_sub:.3f} | category: kappa {k_cat:.3f}")
    text = "\n".join(lines)
    print(text)
    Path("reports/label_audit_agreement.txt").write_text(text, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="groq", choices=["groq", "gemini", "nvidia"])
    ap.add_argument("--model", default="openai/gpt-oss-120b")
    ap.add_argument("--sleep", type=float, default=2.2, help="seconds between calls (free-tier rate limits)")
    ap.add_argument("--limit", type=int, default=0, help="max LLM calls in this run (0 = all)")
    ap.add_argument("--apply", action="store_true", help="turn the reviewed decisions into label fixes")
    ap.add_argument("--agreement", action="store_true", help="LLM vs final labels (run after the fixes)")
    args = ap.parse_args()
    apply() if args.apply else agreement(args) if args.agreement else run(args)


if __name__ == "__main__":
    main()
