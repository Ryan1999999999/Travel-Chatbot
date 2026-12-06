"""Module 6 - Streamlit interface: chat with the travel agency assistant, see what each module decided, rate answers.

Every turn is logged in data/feedback.db (SQLite, local only, not in Git) with the module outputs, the answer,
the latencies and, when given, the user's 👍 / 👎 and comment. scripts/feedback_report.py summarizes it.

Run (from the project root):
    python -m streamlit run app.py
"""
import html
import json
import sqlite3
import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st

from src.apis import ATTRIBUTION
from src.destinations import CREDIT as WIKIVOYAGE_CREDIT
from src.pipeline import Pipeline

DB = Path("data/feedback.db")
LANG_NAMES = {"fr": "Français", "en": "English", "msa": "العربية الفصحى", "tn_ar": "تونسي (حروف عربية)",
              "tn_lat": "Tounsi (arabizi)"}
EXAMPLES = ["kifech ta9s ghodwa f djerba?", "9adech 100 euro b dinar?", "Famma vol direct men Tunis l Paris ?",
            "Quel hôtel me conseillez-vous à Hammamet du 10 au 15 juillet ?", "When is the best time to visit Tozeur?",
            "قداش الحرارة في توزر غدوة؟", "louage men tunis l sousse b9adech?",
            "win nemchi l chahr el 3sal fel sif?", "chnowa akla mechhoura f torkya?"]


# ---------------------------------------------------------------- storage
def db() -> sqlite3.Connection:
    DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("""CREATE TABLE IF NOT EXISTS turns (
        id TEXT PRIMARY KEY, ts TEXT, session TEXT, query TEXT, lang TEXT, is_travel INTEGER, filter_by TEXT,
        filter_score REAL, category TEXT, subcategory TEXT, category_conf REAL, places TEXT, dates TEXT,
        simulated INTEGER, answer TEXT, answered_by TEXT, total_ms REAL, trace TEXT,
        rating INTEGER, comment TEXT, rated_ts TEXT)""")
    return con


def log_turn(turn_id: str, res: dict, total_ms: float) -> None:
    with db() as con:
        con.execute("INSERT INTO turns VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,NULL,NULL)", (
            turn_id, datetime.now().isoformat(timespec="seconds"), st.session_state.session, res["query"],
            res["lang"], int(res["travel"]["is_travel"]), res["travel"]["decided_by"], res["travel"]["score"],
            res.get("category"), res.get("subcategory"), res.get("category_confidence"),
            json.dumps([p["name"] for p in res.get("places") or []], ensure_ascii=False),
            json.dumps(res.get("dates") or [], ensure_ascii=False), int(res.get("simulated", False)),
            res["answer"], res["answered_by"], round(total_ms, 1),
            json.dumps(res, ensure_ascii=False, default=str)))


def rate(turn_id: str, rating: int, comment: str = "") -> None:
    with db() as con:
        con.execute("UPDATE turns SET rating = ?, comment = ?, rated_ts = ? WHERE id = ?",
                    (rating, comment, datetime.now().isoformat(timespec="seconds"), turn_id))


def stats() -> tuple[int, int, int]:
    try:
        with db() as con:
            n, rated, up = con.execute("SELECT COUNT(*), COUNT(rating), COALESCE(SUM(rating = 1), 0) "
                                       "FROM turns").fetchone()
        return n, rated, up
    except sqlite3.Error:
        return 0, 0, 0


# ---------------------------------------------------------------- app
@st.cache_resource(show_spinner="Chargement des modèles…")
def load_bot() -> Pipeline:
    return Pipeline()


def show_text(text: str) -> None:
    """dir="auto": Arabic answers are displayed right-to-left, Latin ones left-to-right."""
    st.markdown(f'<div dir="auto" style="white-space: pre-wrap">{html.escape(text)}</div>',
                unsafe_allow_html=True)


def show_meta(m: dict, i: int, details: bool) -> None:
    res = m["res"]
    parts = [f"🌐 {LANG_NAMES.get(res['lang'], res['lang'])}"]
    if res["travel"]["is_travel"]:
        parts.append(f"🧭 {res['category']} › {res['subcategory']}"
                     + (" (LLM)" if res.get("category_decided_by", "").startswith("LLM") else ""))
    else:
        parts.append("🚫 hors voyage")
    parts += [f"🔎 filtre : {res['travel']['decided_by']}", f"🤖 {res['answered_by']}", f"⏱ {m['total_ms']:.0f} ms"]
    st.caption(" · ".join(parts))
    prefs = res.get("preferences") or {}
    shown = prefs.get("trip_types", []) + prefs.get("tags", []) + (["food"] if prefs.get("food") else [])
    if shown:
        st.caption("🎯 préférences : " + ", ".join(shown))
    if (res.get("llm") or {}).get("script_rewrite"):
        st.caption(f"🔤 réponse réécrite en lettres latines ({res['llm']['script_rewrite']})")
    if res.get("context_used"):
        st.caption("↩️ " + ", ".join(res["context_used"]))
    if res.get("simulated"):
        st.caption("🧪 Données de l'agence simulées (démo) : offres, noms et prix fictifs.")
    for a in res.get("attribution") or []:
        st.caption(a)
    if details:
        with st.expander("Détails des modules"):
            st.json(json.loads(json.dumps(res, ensure_ascii=False, default=str)), expanded=False)

    if m.get("rating") is not None:
        st.caption("Merci pour votre retour " + ("👍" if m["rating"] == 1 else "👎"))
        return
    c1, c2, _ = st.columns([1, 1, 10])
    if c1.button("👍", key=f"up{i}", help="Bonne réponse"):
        rate(m["id"], 1)
        m["rating"] = 1
        st.rerun()
    if c2.button("👎", key=f"down{i}", help="Mauvaise réponse"):
        m["asking_comment"] = True
    if m.get("asking_comment"):
        with st.form(key=f"form{i}", clear_on_submit=True):
            comment = st.text_input("Qu'est-ce qui n'allait pas ? (facultatif)")
            if st.form_submit_button("Envoyer"):
                rate(m["id"], -1, comment)
                m["rating"], m["asking_comment"] = -1, False
                st.rerun()


def main() -> None:
    st.set_page_config(page_title="Assistant agence de voyage", page_icon="✈️", layout="centered")
    ss = st.session_state
    ss.setdefault("session", uuid.uuid4().hex[:12])
    ss.setdefault("messages", [])
    ss.setdefault("dialog", {})

    with st.sidebar:
        st.header("✈️ Assistant voyage")
        st.write("Transport, hébergement, météo, budget et destinations, en **français, anglais, arabe "
                 "standard et tunisien** (lettres arabes ou arabizi).")
        details = st.toggle("Afficher les détails des modules", value=True)
        if st.button("🗑️ Nouvelle conversation", use_container_width=True):
            ss.messages, ss.dialog, ss.session = [], {}, uuid.uuid4().hex[:12]
            st.rerun()
        st.subheader("Exemples")
        for q in EXAMPLES:
            if st.button(q, key=f"ex_{q}", use_container_width=True):
                ss.pending = q
                st.rerun()
        n, rated, up = stats()
        st.subheader("Retours")
        st.write(f"{n} questions, {rated} notées" + (f", {100 * up / rated:.0f} % 👍" if rated else ""))
        st.caption("Les questions et les notes sont enregistrées localement pour évaluer l'assistant.")
        st.divider()
        for a in ATTRIBUTION + [WIKIVOYAGE_CREDIT]:
            st.caption(a)

    st.title("Assistant de l'agence de voyage")
    try:
        bot = load_bot()
    except Exception as e:  # missing models, missing package...
        st.error(f"Impossible de charger les modèles : {e}. Lancez d'abord `python scripts/train_final.py`.")
        return

    for i, m in enumerate(ss.messages):
        with st.chat_message(m["role"]):
            show_text(m["content"])
            if m["role"] == "assistant":
                show_meta(m, i, details)

    typed = st.chat_input("Votre question (français, English, عربي, tounsi…)")
    query = typed or ss.pop("pending", None)
    if not query:
        return
    ss.messages.append({"role": "user", "content": query})
    with st.spinner("…"):
        t0 = time.perf_counter()
        res, ss.dialog = bot.run(query, ss.dialog)
        total_ms = (time.perf_counter() - t0) * 1000
    turn_id = uuid.uuid4().hex
    log_turn(turn_id, res, total_ms)
    ss.messages.append({"role": "assistant", "content": res["answer"], "res": res, "id": turn_id,
                        "total_ms": total_ms, "rating": None})
    st.rerun()


if __name__ == "__main__":
    main()
