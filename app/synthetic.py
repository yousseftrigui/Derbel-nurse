"""Synthetic data only. No real patient data is used anywhere in this repo."""
import random
from datetime import datetime, timedelta
import numpy as np
from PIL import Image


def synthetic_foot(seed: int = 0, red_patch: bool = False, size: int = 256) -> Image.Image:
    """Skin-toned noisy gradient; optional reddish patch to simulate a change."""
    rng = np.random.default_rng(seed)
    base = np.zeros((size, size, 3))
    base[...] = (200, 150, 130)
    base += np.linspace(-10, 10, size)[None, :, None]
    if red_patch:
        base[70:150, 130:210] = (200, 90, 80)
    base += rng.normal(0, 3, base.shape)
    return Image.fromarray(np.clip(base, 0, 255).astype("uint8"))


def synthetic_glucose(days: int = 14, seed: int = 1) -> list[dict]:
    rnd = random.Random(seed)
    start = datetime(2026, 1, 1, 7, 0)
    out = []
    for d in range(days):
        for hour, tag, mu in [(7, "fasting", 110), (14, "after_meal", 160), (22, "bedtime", 130)]:
            if rnd.random() < 0.15:      # simulate missed readings
                continue
            ts = start + timedelta(days=d, hours=hour - 7)
            out.append({"ts": ts.isoformat(), "mgdl": round(rnd.gauss(mu, 25), 1), "meal_tag": tag})
    return out
