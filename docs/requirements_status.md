# Medical functions and status (feeds Annex B, section 3)

| Need / function | Criterion and evidence / test | Status |
|---|---|---|
| Timestamped, meal-tagged glucose log | API stores ts + tag; `test_glucose_flow` | Met (software) |
| Unit handling (mg/dL, mmol/L, g/L) | `test_unit_conversion` | Met |
| Reject implausible input | `test_rejects_implausible_or_bad_input` | Met |
| Range set by clinician | Query params only; no clinician workflow | Partial |
| Photo quality check | `test_blurry_photo_asks_retake` | Partial (thresholds unvalidated) |
| Day-to-day foot change flag | `test_red_patch_flags_for_review` on synthetic images | Simulated |
| No diagnosis / no false reassurance | `test_never_outputs_a_diagnosis_field`; wording in UI | Partial |
| Clinician-facing report | `GET /report` | Met (JSON only) |
| Daily diet and activity suggestions linked to glucose | `app/diet.py`, `tests/test_nurse_diet.py` (rules, reasons, sources shown) | Simulated (rules unreviewed by a dietitian) |
| Derbel Nurse comfort chatbot with retrieval | `app/nurse.py`, `app/rag.py`, `knowledge/` | Partial (needs API key for AI mode; knowledge notes unreviewed) |
| No dose or medication advice from the chatbot | `app/safety.py` output filter + tests | Partial (pattern-based) |
| Medical verification by a professional | Domain feedback must be genuine | Unmet (TODO) |
| ML scorer trained and evaluated on real public data | `ml/train.py`, `ml/evaluate.py`, `docs/model_card.md` | Partial (code ready, tested metrics/splits; training run pending) |
| Comparison with heuristic baseline | `ml/evaluate.py` reports both on the same test set | Partial (pending run) |
| Validation on real images | Requires licensed public dataset + review | Unmet |
