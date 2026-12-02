"""Split a flat dataset (src/healthy, src/ulcer) into train/val/test folders.

WARNING: this splits by image. If several images come from the same patient/foot,
split by patient instead, otherwise test metrics are optimistic (data leakage).
"""
import argparse
import random
import shutil
from pathlib import Path

EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def split(src: str, dst: str, seed: int = 42, frac=(0.7, 0.15, 0.15)) -> dict:
    rnd, counts = random.Random(seed), {}
    for cls in ("healthy", "ulcer"):
        files = sorted(p for p in (Path(src) / cls).iterdir() if p.suffix.lower() in EXT)
        rnd.shuffle(files)
        n = len(files)
        a, b = int(frac[0] * n), int((frac[0] + frac[1]) * n)
        for name, part in zip(("train", "val", "test"), (files[:a], files[a:b], files[b:])):
            out = Path(dst) / name / cls
            out.mkdir(parents=True, exist_ok=True)
            for p in part:
                shutil.copy2(p, out / p.name)
            counts[f"{name}/{cls}"] = len(part)
    return counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", default="data/dfu")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    print(split(a.src, a.dst, a.seed))
