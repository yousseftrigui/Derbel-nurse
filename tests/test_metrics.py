import numpy as np
from ml import metrics as m


def test_auc_perfect_random_and_ties():
    assert m.auc_roc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert m.auc_roc([0, 1], [0.5, 0.5]) == 0.5
    rng = np.random.default_rng(0)
    y, s = rng.integers(0, 2, 2000), rng.random(2000)
    assert abs(m.auc_roc(y, s) - 0.5) < 0.05


def test_threshold_reaches_target_sensitivity():
    y = np.array([0] * 50 + [1] * 50)
    s = np.concatenate([np.linspace(0, 0.6, 50), np.linspace(0.3, 1, 50)])
    thr = m.threshold_for_sensitivity(y, s, 0.9)
    assert m.confusion(y, s, thr)["sensitivity"] >= 0.9


def test_confusion_counts_and_ci():
    c = m.confusion([0, 0, 1, 1], [0.2, 0.7, 0.4, 0.9], 0.5)
    assert (c["tp"], c["fp"], c["tn"], c["fn"]) == (1, 1, 1, 1)
    lo, hi = m.bootstrap_ci([0, 0, 1, 1] * 10, [0.1, 0.4, 0.6, 0.9] * 10, n=200)
    assert lo <= hi
