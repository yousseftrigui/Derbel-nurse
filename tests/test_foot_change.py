import numpy as np
from app import foot_change as fc
from app.synthetic import synthetic_foot


def arr(**kw):
    return np.asarray(synthetic_foot(**kw), dtype=float)


def test_same_foot_no_change():
    r = fc.compare(arr(seed=1), arr(seed=2))
    assert r["status"] == "no_notable_change"


def test_red_patch_flags_for_review():
    r = fc.compare(arr(seed=1), arr(seed=3, red_patch=True))
    assert r["status"] == "change_detected_review_with_clinician"
    assert r["changed_cells"]


def test_blurry_photo_asks_retake():
    flat = np.full((256, 256, 3), (200, 150, 130), dtype=float)
    assert fc.compare(arr(seed=1), flat)["status"] == "retake_photo"


def test_never_outputs_a_diagnosis_field():
    r = fc.compare(arr(seed=1), arr(seed=3, red_patch=True))
    assert "diagnosis" not in r and "risk" not in r and "disclaimer" in r
