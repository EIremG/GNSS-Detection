import sys
from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "00_Common"))

from data_loader import load_dataset

X, y, groups, folds = load_dataset()

df = X.copy()
df["event_group"] = groups
df["class"] = y.map({0: "SPOOFING", 1: "JAMMING"})
df["fold"] = folds

features = [
    "span2_median",
    "span2_q3",
    "span1_q3",
    "span1_median",
    "rawx_cno_mean",
    "rawx_cno_std",
    "rawx_cno_max",
    "nav_gps_used"
]

print("\n--- OLAY GRUBU BAZINDA OZELLIK ORTALAMALARI ---")

summary = df.groupby(
    ["fold", "event_group", "class"]
)[features].mean().round(3)

print(summary.to_string())

print("\n--- OLAY GRUBU ORNEK SAYILARI ---")
print(
    df.groupby(["fold", "event_group", "class"])
    .size()
    .to_string()
)
