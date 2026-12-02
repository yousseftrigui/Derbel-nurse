"""PIPELINE SMOKE TEST ONLY. Builds a fake healthy/ulcer dataset from synthetic images.
Metrics from this data are meaningless and must never be reported as results."""
import argparse
from pathlib import Path
from app.synthetic import synthetic_foot

ap = argparse.ArgumentParser()
ap.add_argument("--dst", default="data/dfu_synthetic")
ap.add_argument("--n", type=int, default=40, help="images per class per split")
a = ap.parse_args()
seed = 0
for split in ("train", "val", "test"):
    for cls in ("healthy", "ulcer"):
        d = Path(a.dst) / split / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(a.n):
            seed += 1
            synthetic_foot(seed=seed, red_patch=(cls == "ulcer")).save(d / f"{i}.png")
print("Synthetic smoke-test dataset in", a.dst)
