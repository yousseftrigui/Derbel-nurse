"""Evaluate on the held-out TEST split and compare with the redness heuristic baseline.

Usage: python -m ml.evaluate --data data/dfu
Writes models/metrics_test.json and prints a table for docs/model_card.md.
"""
import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

from app import foot_change
from ml.common import load_checkpoint, eval_transform
from ml.metrics import auc_roc, bootstrap_ci, confusion


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/dfu")
    ap.add_argument("--ckpt", default="models/foot_cls.pt")
    ap.add_argument("--out", default="models/metrics_test.json")
    a = ap.parse_args()

    model, ck = load_checkpoint(a.ckpt)
    ds = datasets.ImageFolder(f"{a.data}/test", eval_transform(ck["size"]))
    y = np.array(ds.targets)
    probs = []
    with torch.no_grad():
        for x, _ in DataLoader(ds, batch_size=32):
            probs.extend(torch.sigmoid(model(x).squeeze(1)).tolist())
    p = np.array(probs)
    thr = ck["threshold"]                      # fixed on VAL; not re-tuned on test

    base = np.array([foot_change.redness_grid(foot_change.load(path)).max()
                     for path, _ in ds.samples])
    cm = confusion(y, p, thr)
    wrong = [ds.samples[i][0] for i in np.where((p >= thr).astype(int) != y)[0]]
    res = {
        "n_test": int(len(y)), "n_ulcer": int(y.sum()), "threshold_from_val": thr,
        "model_auc": auc_roc(y, p), "model_auc_95ci": bootstrap_ci(y, p),
        "baseline_redness_auc": auc_roc(y, base), "baseline_95ci": bootstrap_ci(y, base),
        "confusion_at_threshold": cm, "misclassified_files": wrong,
    }
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps({k: v for k, v in res.items() if k != "misclassified_files"}, indent=2))
    print(f"{len(wrong)} misclassified, listed in {a.out}: review them (skin tone, lighting, label noise).")


if __name__ == "__main__":
    main()
