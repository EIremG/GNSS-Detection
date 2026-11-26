import sys
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "hybrid_models" / "00_Common"))

from data_loader import load_dataset

X, y, groups, folds = load_dataset()

df = pd.DataFrame({
    "event_group": groups,
    "fold": folds,
    "class": y
})

print("\n--- OLAY GRUBU FOLD KONTROLU ---")

group_fold_counts = df.groupby("event_group")["fold"].nunique()

print("Toplam olay grubu:", groups.nunique())
print("Birden fazla fold'a dagilan olay:", (group_fold_counts > 1).sum())

if (group_fold_counts > 1).any():
    print("\nHATALI GRUPLAR:")
    print(group_fold_counts[group_fold_counts > 1])
else:
    print("BASARILI: Her olay yalnizca tek fold icinde.")

print("\n--- FOLD BAZINDA SINIF DAGILIMI ---")

distribution = pd.crosstab(
    df["fold"],
    df["class"].map({0: "SPOOFING", 1: "JAMMING"})
)

print(distribution.to_string())

print("\n--- OLAY GRUBU SINIF TUTARLILIGI ---")

class_counts = df.groupby("event_group")["class"].nunique()

print("Birden fazla sinif iceren olay grubu:", (class_counts > 1).sum())

if (class_counts > 1).any():
    print(class_counts[class_counts > 1])
else:
    print("BASARILI: Her olay grubu tek bir sinifa ait.")

print("\n--- FOLD BAZINDA OLAY SAYILARI ---")
print(df.groupby("fold")["event_group"].nunique().to_string())

