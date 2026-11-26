
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT / "05_Hybrid_Models"
    / "TriFuse_CNN_GRU"
    / "trifuse_windows_5s_stride2.npz"
)

data = np.load(DATA_PATH)

X = data["X"]
y = data["y"]
groups = data["groups"]
folds = data["folds"]

print("\n--- VERI DOGRULAMA ---")
print("X boyutu:", X.shape)
print("Etiket boyutu:", y.shape)
print("Fold degerleri:", np.unique(folds))
print("Olay grubu:", len(np.unique(groups)))

print("\n--- FOLD DAGILIMI ---")

for fold in sorted(np.unique(folds)):
    mask = folds == fold

    print(f"\nFold {fold}")
    print("Pencere sayisi:", mask.sum())
    print("Spoofing:", np.sum(y[mask] == 0))
    print("Jamming:", np.sum(y[mask] == 1))
    print("Eksik deger:", np.isnan(X[mask]).sum())

print("\n--- OLAY GRUBU KONTROLU ---")

group_fold_counts = pd.DataFrame({
    "group": groups,
    "fold": folds
}).groupby("group")["fold"].nunique()

print("Birden fazla fold'a dagilan grup:",
      (group_fold_counts > 1).sum())

print("\n--- SINIF KONTROLU ---")

group_class_counts = pd.DataFrame({
    "group": groups,
    "class": y
}).groupby("group")["class"].nunique()

print("Birden fazla sinif iceren grup:",
      (group_class_counts > 1).sum())

print("\n--- TAMAMLANDI ---")
