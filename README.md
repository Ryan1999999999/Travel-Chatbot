# Multilingual travel-agency chatbot (French · English · Arabic · Tunisian Arabizi)

A travel-agency chatbot that understands five ways of writing the same question and answers from real data:

| Variety | Example |
| --- | --- |
| French | *Quel temps fera-t-il demain à Djerba ?* |
| English | *What's the weather like in Djerba tomorrow?* |
| Modern Standard Arabic | *كيف سيكون الطقس في جربة غدًا؟* |
| Tunisian Arabic (Arabic script) | *كيفاش الطقس غدوة في جربة؟* |
| Tunisian Arabizi (Latin script + digits) | *kifech ta9s ghodwa f djerba ?* |

University project (Deep Learning / NLP, "Projet 4"). Validated on 8 December 2026.
The full report (in French) describes every dataset, API, model and result.

## What it does

Each message goes through six modules. Classifiers decide when they are confident; an LLM is called only when they hesitate.

1. **Language identification**: 5 classes, character n-gram TF-IDF + logistic regression.
2. **Travel / off-topic filter**: MiniLM embeddings + logistic regression, with an LLM judge when the score is uncertain.
3. **Intent classification**: 5 categories × 3 subcategories (15 intents). TF-IDF with places and dates masked, and an LLM when the confidence is below 0.6.
4. **Entity extraction**: places (77-place dictionary), dates and ranges in 5 languages ("ghodwa", "14/12-16/12", "men 10 l 15 juillet"), and trip preferences (honeymoon, beach, budget…).
5. **Answer generation**: the LLM writes the answer **only from collected data** (weather, exchange rates, destination knowledge base, simulated agency offers), in the user's language and script.
6. **Streamlit interface**: shows what each module decided, collects 👍 / 👎 feedback, and logs to SQLite.

A small dialogue state keeps the last place, dates, preferences and intent ("w f soussa ?" after a weather question keeps the weather intent).

## Key results

The test set has 284 queries, including **126 real questions from 28 Tunisian respondents**, kept for testing only. The split is group-aware, so translations of the same sentence never cross train and test.

| Module | Model | Score |
| --- | --- | --- |
| Language | TF-IDF (deployed) | 0.940 accuracy |
| Language | char-CNN from scratch (33k parameters) | 0.947 accuracy, 0.941 macro-F1 |
| Intent | TF-IDF + masked entities (deployed) | 0.624 macro-F1; 0.587 on real questions |
| Intent | Routed model (MiniLM for fr/en, TF-IDF otherwise) | 0.670 macro-F1; 0.627 on real questions |
| Intent | Cascade classifier → LLM (τ = 0.6) | 0.754 on real questions, same as LLM alone with a third fewer calls |
| Filter | Cascade with LLM judge | keeps 96 % of real travel questions |

Main findings:

- **Label quality mattered more than the model.** An LLM-assisted audit of 522 sentence groups raised the agreement from κ 0.699 to 0.818. Fixing the labels improved scores without changing any model.
- **Real questions matter most.** Adding ~94 real Tunisian questions to training raises intent accuracy from 0.587 to 0.667. No learning curve has flattened.
- **Pre-trained models help French and English, not Tunisian.** MiniLM gets 80 % on French but 43 % on Arabizi; TF-IDF on character n-grams handles Arabizi's free spelling better.

## Data

| Source | Use | Licence |
| --- | --- | --- |
| [MASSIVE](https://github.com/alexa/massive) (Amazon) | fr / en / msa queries; off-topic negatives | CC BY 4.0 |
| [MADAR](https://camel.abudhabi.nyu.edu/madar-parallel-corpus/) | Tunisian Arabic in Arabic script; hard negatives | research use, **not redistributed here** |
| [TUNIZI](https://zenodo.org/records/4275240) | Arabizi off-topic negatives | Zenodo terms |
| LLM-generated sentences, reviewed | fill gaps (Arabizi, empty intents) | project |
| Google Form (28 respondents) | real user questions, test only | respondents' consent |

MADAR-derived files, raw data, trained models, LLM caches and user logs are excluded from this repository (`.gitignore`).

## External APIs

| Service | Provides | Key needed |
| --- | --- | --- |
| [Open-Meteo](https://open-meteo.com/) | geocoding, 16-day forecast, monthly climate | no |
| [ExchangeRate-API](https://www.exchangerate-api.com/) (open endpoint) | exchange rates | no |
| Wikivoyage, Wikidata, Eurostat, OpenStreetMap (Overpass) | destination knowledge base (77 places) | no |
| [Groq](https://console.groq.com/) — `openai/gpt-oss-120b` | answers, LLM judge, intent fallback | `GROQ_API_KEY` |
| [Google AI Studio](https://aistudio.google.com/) — Gemini Flash-Lite | fallback LLM | `GEMINI_API_KEY` |

Hotel, flight and price offers are **simulated** (invented names, flagged in the interface): no free API covers Tunisian agencies.

## Project structure

```
app.py                  Streamlit interface
src/
  pipeline.py           the six modules chained, dialogue state, degraded modes
  places.py, dates.py   module 4: places and dates (rule-based, 5 languages)
  trip.py               trip preferences (honeymoon, beach, budget…)
  llm.py                LLM calls (Groq, Gemini), prompts, judges
  apis.py               Open-Meteo and exchange-rate clients
  catalog.py            simulated agency offers
  destinations.py       destination knowledge base: suggestions, activities, dishes
  textprep.py           entity masking (<loc>, <date>)
scripts/                data preparation, training, evaluation (see below)
tests/                  unit tests (dates, places, catalogue, APIs, enrichment)
reports/                evaluation outputs (scores, confusions, learning curves)
xlmr_kaggle.ipynb       XLM-R fine-tuning on a Kaggle GPU
```

## Run the chatbot

Python 3.11. On Windows, use `python -m …` (some setups block the `.exe` launchers).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install streamlit pytest
```

Create a `.env` file at the project root:

```
GROQ_API_KEY=your_key
GEMINI_API_KEY=your_key
```

The trained models (`models/`) are not in the repository: train them first (next section), then:

```bash
python -m streamlit run app.py
```

Without internet the chatbot runs in **degraded mode**: the classifiers still work, but answers need the LLM and live data. To skip Hugging Face network checks once MiniLM is cached, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.

## Reproduce the results

The raw datasets must be downloaded separately (see Data). Then:

| Step | Command |
| --- | --- |
| Prepare the sources | `python scripts/prepare_massive.py`, `prepare_madar.py`, `prepare_form.py`, `prepare_ood.py`, `prepare_ood_madar.py`, `prepare_ood_tunizi.py` |
| Annotation sheet and splits | `python scripts/build_annotation_sheet.py`, `merge_annotations.py`, `make_splits.py` |
| Label audit and fixes | `python scripts/llm_label_audit.py`, then `--apply`, then `python scripts/apply_label_fixes.py` |
| Retrain and re-evaluate everything | `.\scripts\rerun_all.ps1` (Windows PowerShell) |
| XLM-R on GPU | `python scripts/export_for_kaggle.py`, then `xlmr_kaggle.ipynb` on Kaggle |
| Destination knowledge base | `python scripts/build_destinations.py`, then `enrich_destinations.py` |
| Final models for the chatbot | `python scripts/train_final.py` |
| Tests | `python -m pytest tests -q` |
| Feedback summary | `python scripts/feedback_report.py` |

## Limitations

- Single annotator: no inter-annotator agreement. The LLM agreement is not a substitute.
- Label audit stopped at 522 of 902 groups (free LLM quota).
- Few real questions: 126 travel and 16 off-topic, so confidence intervals are wide.
- No end-to-end evaluation of the full chain on real questions.
- Agency offers are simulated, and answers depend on a free LLM API.

## Credits

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0). Rates by [ExchangeRate-API](https://www.exchangerate-api.com/). Destination information: Wikivoyage (CC BY-SA 4.0), Wikidata (CC0), Eurostat, © OpenStreetMap contributors (ODbL).
