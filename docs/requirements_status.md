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
| Medical verification by a professional | Domain feedback must be genuine | Unmet (TODO) |
| Validation on real images | Requires licensed public dataset + review | Unmet |
