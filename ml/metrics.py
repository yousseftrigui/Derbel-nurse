"""Evaluation metrics in plain numpy (no torch needed). y = 1 means 'ulcer'."""
import numpy as np


def auc_roc(y, s) -> float:
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos, neg = s[y == 1], np.sort(s[y == 0])
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    less = np.searchsorted(neg, pos, side="left")
    leq = np.searchsorted(neg, pos, side="right")
    return float((less + 0.5 * (leq - less)).sum() / (len(pos) * len(neg)))


def confusion(y, s, thr: float) -> dict:
    y, pred = np.asarray(y), (np.asarray(s) >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
            "specificity": tn / (tn + fp) if tn + fp else float("nan")}


def threshold_for_sensitivity(y, s, target: float = 0.90) -> float:
    """Highest threshold that still reaches the target sensitivity.
    Safety choice: we prefer missing fewer lesions over fewer false alarms."""
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    pos = s[y == 1]
    for thr in sorted(set(s.tolist()), reverse=True):
        if (pos >= thr).mean() >= target:
            return float(thr)
    return float(s.min())


def bootstrap_ci(y, s, fn=auc_roc, n: int = 1000, seed: int = 0, alpha: float = 0.05):
    y, s = np.asarray(y), np.asarray(s)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        v = fn(y[idx], s[idx])
        if not np.isnan(v):
            vals.append(v)
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))
