# Medical need and scope

- **Population:** adults with type 1 or type 2 diabetes managed outpatient.
- **Care stage:** daily self-monitoring between consultations.
- **Functional need:** make daily data visible and comparable so the clinician can review it
  (spec Track 2-A: "scattered readings, sometimes without timestamps or context").
- **Context:** IDF Diabetes Atlas 2025 reports ~1.39M adults with diabetes in Tunisia (2024),
  31.7% undiagnosed. Daily foot inspection is standard self-care advice.
  TODO: add exact references (IDF Atlas, ADA Standards of Care 2026, WHO) with page/section.

## Project assumptions (to verify with a clinician)
| Assumption | Where | Status |
|---|---|---|
| Default range 70-180 mg/dL used only to summarize | `app/glucose.py` | Assumption; clinician must set the real range |
| Plausible meter range 20-600 mg/dL (input sanity check) | `app/glucose.py` | Assumption |
| Redness change between photos is a useful prompt to consult | `app/foot_change.py` | Unvalidated heuristic |
| Same-angle, same-lighting photos | capture guide | Not enforced yet |

## Out of scope
Diagnosis, ulcer grading, urgency triage, insulin/dose suggestions, diet prescriptions.
