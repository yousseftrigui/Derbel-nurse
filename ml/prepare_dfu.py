"""Organize the raw DFU download into a leak-safe train/val/test dataset.

Usage: python -m ml.prepare_dfu --src path/to/DFU --dst data

What it does (and why):
1. Keeps only the labelled PATCHES (Normal skin vs Abnormal/Ulcer) for the classifier.
2. Removes exact duplicates (md5). The raw healthy folder is ~55% duplicates; leaving them in
   would put identical images in train AND test and inflate every metric.
3. Groups near-duplicates (same image flipped/rotated/re-cropped slightly) and keeps each
   group inside ONE split (group-aware split), because no patient IDs are available.
4. Puts whole-foot photos (Original Images, TestSet) in a separate demo folder: the patches were
   likely cropped from them, so they must never be mixed with patch splits.
5. Excludes folders that are not diabetic-foot data (see EXCLUDED in the notes).
Writes manifest.csv (every file traced to its original) and DATASET_NOTES.md.
"""
import argparse
import csv
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png"}
PATCH_DIRS = {"Patches/Abnormal(Ulcer)": "ulcer", "Patches/Normal(Healthy skin)": "healthy"}
WHOLE_DIRS = {"Original Images": "original", "TestSet": "testset"}
EXCLUDED = {
    "Transfer-Learning images/Wound Images2": "non-foot wounds (hand, knee, shin) and watermarked stock photos",
    "Transfer-Learning images/Wound Images": "wound photos, mostly not diabetic foot; heavy overlap with Wound Images2",
    "Transfer-Learning images/internetSet": "scraped internet images; 121/137 are exact copies of TestSet; licensing unclear",
    "Transfer-Learning images/samples": "36 mixed sample images, not labelled for this task",
}


def md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def feats(p: Path):
    im = Image.open(p).convert("RGB")
    g = np.asarray(im.convert("L").resize((16, 16)), dtype=float)
    rgb = np.asarray(im.resize((8, 8)), dtype=float).mean((0, 1))
    return g, rgb


def variants(g):
    out = []
    for k in range(4):
        r = np.rot90(g, k)
        out += [r, r[:, ::-1]]
    return out


def near_dup_groups(paths, ham=8, color=12):
    """Union-find over images that match (under flips/rotations) in structure and colour."""
    n = len(paths)
    G, C = zip(*[feats(p) for p in paths])
    base = np.array([(g > g.mean()).flatten() for g in G])                       # (n,256)
    var = np.array([[(v > v.mean()).flatten() for v in variants(g)] for g in G])  # (n,8,256)
    C = np.array(C)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s in range(0, n, 50):
        blk = base[s:s + 50]
        d = (blk[:, None, None, :] != var[None]).sum(-1).min(-1)                  # (b,n)
        cd = np.abs(C[s:s + 50, None, :] - C[None]).max(-1)
        for bi, i in enumerate(range(s, min(s + 50, n))):
            for j in np.where((d[bi] <= ham) & (cd[bi] <= color))[0]:
                if j != i:
                    parent[find(i)] = find(int(j))
    return [find(i) for i in range(n)]


def assign_splits(groups, frac, rng):
    """groups: {gid: [idx,...]} -> {idx: split}, balancing by image count."""
    total = sum(len(v) for v in groups.values())
    target = {s: f * total for s, f in zip(("train", "val", "test"), frac)}
    cur = {s: 0 for s in target}
    out = {}
    order = list(groups)
    rng.shuffle(order)
    order.sort(key=lambda g: -len(groups[g]))          # big groups first for better balance
    for g in order:
        s = max(target, key=lambda k: target[k] - cur[k])
        for i in groups[g]:
            out[i] = s
        cur[s] += len(groups[g])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", default="data")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    src, dst, rng = Path(a.src), Path(a.dst), random.Random(a.seed)
    rows, stats = [], {}

    for sub, cls in PATCH_DIRS.items():
        files = sorted(p for p in (src / sub).iterdir() if p.suffix.lower() in EXTS)
        seen, uniq = set(), []
        for p in files:
            h = md5(p)
            if h not in seen:
                seen.add(h)
                uniq.append((p, h))
        gid = near_dup_groups([p for p, _ in uniq])
        groups = defaultdict(list)
        for i, g in enumerate(gid):
            groups[g].append(i)
        split = assign_splits(groups, (0.7, 0.15, 0.15), rng)
        stats[cls] = {"raw": len(files), "unique": len(uniq), "groups": len(groups),
                      "largest_group": max(len(v) for v in groups.values())}
        for i, (p, h) in enumerate(uniq):
            new = dst / "dfu" / split[i] / cls / f"{cls}_{i:04d}{p.suffix.lower()}"
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, new)
            rows.append([str(new.relative_to(dst)), str(p.relative_to(src)), h, cls, split[i], gid[i]])

    seen = set()
    for sub, tag in WHOLE_DIRS.items():
        files = sorted(p for p in (src / sub).iterdir() if p.suffix.lower() in EXTS)
        k = 0
        for p in files:
            h = md5(p)
            if h in seen:
                continue
            seen.add(h)
            new = dst / "whole_foot_ulcer" / tag / f"{tag}_{k:04d}{p.suffix.lower()}"
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, new)
            rows.append([str(new.relative_to(dst)), str(p.relative_to(src)), h, "ulcer_whole_foot_unverified", "demo_only", ""])
            k += 1
        stats[tag] = {"raw": len(files), "unique_kept": k}

    with open(dst / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "original_path", "md5", "class", "split", "near_dup_group"])
        w.writerows(rows)

    cnt = Counter((r[4], r[3]) for r in rows if r[4] in {"train", "val", "test"})
    lines = ["# Dataset notes (generated by ml/prepare_dfu.py)", "",
             "## Classifier data: `dfu/{train,val,test}/{healthy,ulcer}`", "",
             "| split | healthy | ulcer |", "|---|---|---|"]
    for s in ("train", "val", "test"):
        lines.append(f"| {s} | {cnt[(s, 'healthy')]} | {cnt[(s, 'ulcer')]} |")
    lines += ["", "## Cleaning", ""]
    for cls in ("healthy", "ulcer"):
        s = stats[cls]
        lines.append(f"- {cls}: {s['raw']} raw -> {s['unique']} after exact-duplicate removal -> "
                     f"{s['groups']} near-duplicate groups (largest: {s['largest_group']}); "
                     "each group kept inside one split.")
    lines += ["", "## Demo only: `whole_foot_ulcer/`", "",
              f"- original: {stats['original']['unique_kept']} unique of {stats['original']['raw']}; "
              f"testset: {stats['testset']['unique_kept']} unique of {stats['testset']['raw']}.",
              "- Folder-level label only (ulcer); not individually verified. Do NOT use to test a "
              "patch-trained model: patches were probably cropped from these photos (leakage).", "",
              "## Excluded", ""]
    lines += [f"- `{k}`: {v}" for k, v in EXCLUDED.items()]
    lines += ["", "## Caveats", "",
              "- No patient IDs: group-aware splitting reduces but cannot remove leakage.",
              "- Patches are 224x224 crops; app photos are whole-foot images (domain gap).",
              "- Check the dataset's license and cite the source before publishing anything.", ""]
    (dst / "DATASET_NOTES.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
