"""Glucose logging helpers: unit conversion, validation, summary.

Medical assumptions (see docs/medical_scope.md):
- Target range defaults to 70-180 mg/dL. This is a PROJECT ASSUMPTION; the
  real range must be set by the patient's clinician.
- The app never suggests dose or treatment changes.
"""
from statistics import mean

UNIT_TO_MGDL = {"mg/dL": 1.0, "mmol/L": 18.016, "g/L": 100.0}  # g/L is common in Tunisia
MEAL_TAGS = {"fasting", "before_meal", "after_meal", "bedtime", "other"}
PLAUSIBLE_MGDL = (20.0, 600.0)  # meter range sanity check, not a clinical threshold
DEFAULT_RANGE_MGDL = (70.0, 180.0)


def to_mgdl(value: float, unit: str) -> float:
    if unit not in UNIT_TO_MGDL:
        raise ValueError(f"unit must be one of {sorted(UNIT_TO_MGDL)}")
    return round(value * UNIT_TO_MGDL[unit], 1)


def validate_reading(value: float, unit: str, meal_tag: str) -> float:
    """Return the value in mg/dL or raise ValueError (missing/implausible input)."""
    if meal_tag not in MEAL_TAGS:
        raise ValueError(f"meal_tag must be one of {sorted(MEAL_TAGS)}")
    mgdl = to_mgdl(value, unit)
    lo, hi = PLAUSIBLE_MGDL
    if not lo <= mgdl <= hi:
        raise ValueError(
            f"{mgdl} mg/dL is outside the plausible meter range {lo}-{hi}; "
            "check the value and unit"
        )
    return mgdl


def summarize(readings: list[dict], low: float = DEFAULT_RANGE_MGDL[0],
              high: float = DEFAULT_RANGE_MGDL[1]) -> dict:
    """readings: [{'mgdl': float, 'meal_tag': str, 'ts': iso str}, ...]

    Note: share of spot readings in range, NOT CGM time-in-range.
    """
    if not readings:
        return {"count": 0, "message": "No readings yet."}
    vals = [r["mgdl"] for r in readings]
    n = len(vals)
    below = sum(v < low for v in vals)
    above = sum(v > high for v in vals)
    by_tag: dict[str, list[float]] = {}
    for r in readings:
        by_tag.setdefault(r["meal_tag"], []).append(r["mgdl"])
    return {
        "count": n,
        "mean_mgdl": round(mean(vals), 1),
        "min_mgdl": min(vals),
        "max_mgdl": max(vals),
        "range_used_mgdl": [low, high],
        "pct_in_range": round(100 * (n - below - above) / n, 1),
        "pct_below": round(100 * below / n, 1),
        "pct_above": round(100 * above / n, 1),
        "mean_by_meal_tag": {k: round(mean(v), 1) for k, v in by_tag.items()},
        "note": "Share of spot readings; range is an assumption until set by a clinician.",
    }
