\## Module 5 — APIs (2026-12-05)

\- Live test OK: weather + monthly climate (Djerba, Paris), 100 EUR = 334.86 TND. Cache: 0.0001 s on repeat.

\- First call 1.3–2.6 s for 4 sequential calls (geocode, forecast, archive, rates); one question needs 1–2.

\- Geocoder fails on user spellings from the form: touzer, Jandouba, "Ain Draham" → not found.

\- Worse: "soussa" → Soussac (France), a silent wrong match. → Module 4 must normalize place names

&#x20; (variants → canonical name + country) before any API call.

\## Module 4 — places (2026-12-05)

\- Gazetteer of \~85 places (34 Tunisian cities, foreign cities, countries, regions), variants in

&#x20; Latin, Arabizi and Arabic, most taken from the form answers.

\- Matching: normalization → longest phrase first → glued prepositions (lcanada, لجربة) → fuzzy (difflib, 0.85).

\- On the 97 real form answers: 21/21 places found, 0 false positives (taxi, train, visa, sfara never matched).

\- Geocoding with canonical name + country code: 73/75 found; Aïn Draham and Ksar Ghilane unknown,

&#x20; Mecca → "Mecca East" (wrong place) → fixed coordinates for these 3.

\- 76 of 97 real answers contain NO place → clarification question will be needed often

&#x20; (or the intent doesn't need one, e.g. visa questions).

