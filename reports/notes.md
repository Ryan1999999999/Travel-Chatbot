\## Module 5 — APIs (2026-12-05)

\- Live test OK: weather + monthly climate (Djerba, Paris), 100 EUR = 334.86 TND. Cache: 0.0001 s on repeat.

\- First call 1.3–2.6 s for 4 sequential calls (geocode, forecast, archive, rates); one question needs 1–2.

\- Geocoder fails on user spellings from the form: touzer, Jandouba, "Ain Draham" → not found.

\- Worse: "soussa" → Soussac (France), a silent wrong match. → Module 4 must normalize place names

&#x20; (variants → canonical name + country) before any API call.

\## Module 4 — dates (2026-12-05)

\- Rule-based (no library handles Tunisian: ghodwa, nhar sebt, lilet ras el 3am). Types: date, range, duration, event.

\- Past dates → next occurrence. Tunisian ambiguities: jem3a = Friday after "nhar", else "a week";

&#x20; chta = winter after "f/fel", else rain (ignored). "May"/"été" alone not taken as dates.

\- Checked on 97 real answers + 346 generated sentences: all dates correct, 0 false positives.

&#x20; 3 bugs found and fixed on real data: "el semaine hedhi" (Tunisian word order), "lhad jay" (next Sunday), surface cut.

\- Limitation: English month-first ranges ("July 10 to 15") not handled.

\- 36 unit tests (dates 18, places 10, APIs 8), "today" fixed for reproducibility.

\## Module 2 — travel filter (2026-12-05)

\- v1: One-Class SVM, threshold optimizing macro-F1: MiniLM kept only 67 % of travel (63 % non-travel rejected);

&#x20; TF-IDF kept 3 % (rejects everything). Errors: short hotel-service questions rejected ("Is breakfast included?");

&#x20; "alarme pour le vol du matin" accepted.

\- Data finding: MASSIVE ar-SA ("msa") is often Saudi/Gulf dialect (وش, أبي, حقي) — also affects module 1 labels.

\- Hard negatives added: 120 MADAR sentences out of scope (restaurant, shopping, health...), Tunis + MSA, reviewed.

\- v2: threshold = keep >= 90 % of travel on val, then max rejection. Non-travel split in thirds by group\_id.

&#x20; Test (travel kept / non-travel rejected / easy MASSIVE / hard MADAR / ms per query):

&#x20;   tfidf  ocsvm   83.4 / 3.9  / 5.1  / 2.0  / 6.7

&#x20;   tfidf  knn     80.0 / 37.1 / 44.9 / 25.0 / 5.6

&#x20;   tfidf  logreg  89.7 / 49.6 / 57.7 / 37.0 / 5.7

&#x20;   minilm ocsvm   88.6 / 48.0 / 60.9 / 28.0 / 19.3

&#x20;   minilm knn     92.0 / 45.3 / 60.9 / 21.0 / 24.8

&#x20;   minilm logreg  92.6 / 71.5 / 89.7 / 43.0 / 18.8   <- chosen

\- Findings: representation matters most for one-class; negatives add +23 pts rejection at equal travel kept;

&#x20; kNN no better than OCSVM; hard negatives remain hard (43 %). Caveats: 1 split, no Arabizi negatives yet.

\## Real users (2026-12-05) — 28 form respondents, 142 sentences, human-verified labels

\- Labels: form rows pre-labelled by LLM + annotator's own, all verified by the annotator (142/142).

&#x20; Frequent confusion: meilleure\_periode vs meteo\_prevision (9 corrections). 16 answers hors\_voyage (11 %).

\- Module 1 on test (301, incl. \~125 real Arabizi): generated tn\_lat 100 % vs real tn\_lat \~92 % for both

&#x20; TF-IDF and char-CNN. Errors: French/English code-switching, very short queries, mixed scripts,

&#x20; debatable labels ("Prix 1TND en USD" = French?).

\- Module 2: real Tunisian off-topic rejected only 25 % (4/16) by the best method (MiniLM+logreg),

&#x20; 0 % by TF-IDF+logreg. Hypothesis: shortcut "Arabizi => travel" (no Arabizi negatives in training).

&#x20; Small n (16). Fix to test: Arabizi negatives (TUNIZI) in training, form kept in test.



\## Module 2 — Arabizi negatives (2026-12-05)

\- Hypothesis: shortcut "Arabizi => travel" (no Arabizi negatives in training).

\- Intervention: 300 TUNIZI sentences (YouTube comments, Zenodo 4275240; 57k usable, 353 dropped for travel

&#x20; words), split in thirds like other negatives; form answers kept in test only.

\- MiniLM+logreg, before -> after: real Tunisian off-topic 25.0 -> 43.8 % (4 -> 7 of 16); TUNIZI 92.0 %;

&#x20; MASSIVE 89.7 -> 74.0 %; MADAR 43.0 -> 30.2 %; travel kept 92.7 -> 88.0 %.

\- Domain mismatch: TUNIZI = long comments, form off-topic = short questions -> model partly learns style.

&#x20; One-class methods gain nothing (MiniLM OCSVM rejects 7 % of TUNIZI). Small n (16) for real users.

\- Decision: keep MiniLM+logreg with TUNIZI; limitation documented.

