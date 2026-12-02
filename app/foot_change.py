"""Day-to-day foot photo comparison (change detection, NOT diagnosis).

Heuristic: photo quality check, then per-cell 'redness' difference between a
reference photo and the new photo. Output is always 'review with your
clinician' or 'no notable change'. It never labels a lesion or gives a risk
verdict. Not clinically validated (see docs/safety_and_limitations.md).
"""
import numpy as np
from PIL import Image

SIZE = 256
GRID = 4
MIN_SHARPNESS = 30.0      # variance of Laplacian; below -> blurry
MIN_BRIGHT, MAX_BRIGHT = 60.0, 220.0
CHANGE_THRESHOLD = 0.05   # per-cell redness-index delta; tune on validation data

DISCLAIMER = ("Decision support only. This is not a diagnosis. "
              "Show any change to your doctor or podiatrist.")


def load(src) -> np.ndarray:
    img = Image.open(src).convert("RGB").resize((SIZE, SIZE))
    return np.asarray(img, dtype=float)


def quality_check(arr: np.ndarray) -> dict:
    gray = arr.mean(axis=2)
    lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
           + gray[1:-1, :-2] + gray[1:-1, 2:])
    sharp, bright = float(lap.var()), float(gray.mean())
    issues = []
    if sharp < MIN_SHARPNESS:
        issues.append("image_blurry")
    if bright < MIN_BRIGHT:
        issues.append("too_dark")
    if bright > MAX_BRIGHT:
        issues.append("overexposed")
    return {"ok": not issues, "issues": issues,
            "sharpness": round(sharp, 1), "brightness": round(bright, 1)}


def redness_grid(arr: np.ndarray) -> np.ndarray:
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    idx = (r - (g + b) / 2) / 255.0
    step = SIZE // GRID
    return idx.reshape(GRID, step, GRID, step).mean(axis=(1, 3))


def compare(prev: np.ndarray, cur: np.ndarray) -> dict:
    q = quality_check(cur)
    if not q["ok"]:
        return {"status": "retake_photo", "quality": q, "disclaimer": DISCLAIMER}
    # match global brightness so lighting differences are not read as change
    cur = cur * (prev.mean() / max(cur.mean(), 1e-6))
    delta = redness_grid(cur) - redness_grid(prev)
    cells = [{"row": int(i), "col": int(j), "delta": round(float(delta[i, j]), 3)}
             for i in range(GRID) for j in range(GRID)
             if abs(delta[i, j]) >= CHANGE_THRESHOLD]
    return {
        "status": "change_detected_review_with_clinician" if cells else "no_notable_change",
        "changed_cells": cells,
        "max_abs_delta": round(float(np.abs(delta).max()), 3),
        "threshold": CHANGE_THRESHOLD,
        "quality": q,
        "disclaimer": DISCLAIMER,
    }
