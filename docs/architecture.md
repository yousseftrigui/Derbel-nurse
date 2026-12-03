# Architecture

```mermaid
flowchart LR
  P[Patient] -->|glucose + meal tag| API[FastAPI]
  P -->|foot photo| API
  API --> V[Validation / units]
  API --> Q[Photo quality check]
  Q --> C[Change detection vs previous photo]
  Q --> M[ML scorer, optional]
  M --> DB
  V --> DB[(SQLite)]
  C --> DB
  DB --> R[Report endpoint]
  R --> D[Clinician reviews]
```

## Flows
1. `POST /glucose` → unit conversion → plausibility check → store (mg/dL).
2. `POST /foot/{patient}/{side}` → quality check → baseline or comparison → store result.
3. `GET /report/{patient}` → glucose summary + recent foot checks + disclaimer.

## Data and provenance
Synthetic only (`app/synthetic.py`). Every photo result stores the threshold, changed cells and
quality metrics, so each alert can be traced to variables (spec: explainability and traceability).

## Planned (not implemented)
Guided capture overlay, mobile UI, trained segmentation model on public foot-ulcer datasets
(check licenses), encryption at rest, auth and access permissions.
