# Diabetic Foot & Glucose Tracker

HackNHeal 2026 · Track 02 (Systemic Diseases & Diabetes) · Area A, Clinical monitoring

> Decision support only. No diagnosis, no triage, no dose or treatment advice.
> Synthetic data only; no real patient data is used in this repo.

## Problem
People with diabetes bring scattered glucose readings (no time, no meal context) to
consultations and have no structured way to inspect their feet day to day, so changes
are noticed late and the doctor gets fragmented information.

## What it does
1. **Glucose log**: timestamped, meal-tagged, unit-aware (mg/dL, mmol/L, g/L), with
   input validation and a summary for the clinician.
2. **Daily foot photo**: quality check (blur / lighting), then comparison with the previous
   photo of the same side. Output is `change_detected_review_with_clinician` or
   `no_notable_change`, never a diagnosis.
3. **Clinician report**: glucose summary + photo-check history in one endpoint.

## Derbel Nurse and daily tips
A comforting AI companion (RAG over `knowledge/`) and rule-based diet and activity tips linked to
the day's glucose. Details, safety layers and setup: [`docs/nurse_and_diet.md`](docs/nurse_and_diet.md).

## ML model
`ml/` fine-tunes MobileNetV3-small on a public healthy-vs-ulcer dataset and evaluates it against the
heuristic baseline. The trained weights are **not** included: follow [`ml/README.md`](ml/README.md)
and fill [`docs/model_card.md`](docs/model_card.md) with your real results. Without weights the app
uses the heuristic only.

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
pytest -q
python -m scripts.generate_synthetic_data
uvicorn app.main:app --reload      # docs at http://127.0.0.1:8000/docs
```

## Repo map
| Path | Purpose |
|---|---|
| `app/glucose.py` | units, validation, summary |
| `app/foot_change.py` | photo quality check + change detection |
| `app/main.py` | FastAPI endpoints + SQLite |
| `app/model.py` | optional ML scorer (falls back to heuristic if no weights) |
| `ml/` | split, train, evaluate, metrics (numpy), smoke-test data |
| `app/synthetic.py` | synthetic glucose and foot images |
| `tests/` | unit and API tests (incl. blurry, implausible and missing-data cases) |
| `docs/` | medical scope, architecture, safety, requirements status (Annex B material) |

## Status
See [`docs/requirements_status.md`](docs/requirements_status.md) for what is met / partial /
simulated / unmet. The change detector is a heuristic and **not clinically validated**.

## Team
| Name | Role | Contribution |
|---|---|---|
| TBD | TBD | TBD |

## License
MIT
