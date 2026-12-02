"""Write synthetic glucose CSV + foot images to data/synthetic/ (demo/test data)."""
import csv
import os
from app.synthetic import synthetic_foot, synthetic_glucose

out = "data/synthetic"
os.makedirs(out, exist_ok=True)
with open(f"{out}/glucose.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["ts", "mgdl", "meal_tag"])
    w.writeheader()
    w.writerows(synthetic_glucose())
synthetic_foot(seed=1).save(f"{out}/foot_day1.png")
synthetic_foot(seed=2).save(f"{out}/foot_day2_same.png")
synthetic_foot(seed=3, red_patch=True).save(f"{out}/foot_day3_change.png")
print("Synthetic data written to", out)
