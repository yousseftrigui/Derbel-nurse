import pytest
from app import glucose


def test_unit_conversion():
    assert glucose.to_mgdl(1.26, "g/L") == 126.0
    assert glucose.to_mgdl(7.0, "mmol/L") == pytest.approx(126.1, abs=0.1)
    assert glucose.to_mgdl(110, "mg/dL") == 110


def test_rejects_implausible_or_bad_input():
    with pytest.raises(ValueError):
        glucose.validate_reading(1000, "mg/dL", "fasting")   # likely unit error
    with pytest.raises(ValueError):
        glucose.validate_reading(120, "mg/dL", "brunch")      # unknown tag
    with pytest.raises(ValueError):
        glucose.validate_reading(120, "bananas", "fasting")


def test_summary_and_empty_case():
    assert glucose.summarize([])["count"] == 0
    rows = [{"mgdl": v, "meal_tag": "fasting", "ts": "x"} for v in (60, 100, 150, 200)]
    s = glucose.summarize(rows)
    assert s["pct_in_range"] == 50.0 and s["pct_below"] == 25.0 and s["pct_above"] == 25.0
