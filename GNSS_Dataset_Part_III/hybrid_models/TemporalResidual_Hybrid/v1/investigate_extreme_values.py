import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("../00_Common").resolve()))
from data_loader import load_dataset, DATA_PATH

X, y, groups, folds = load_dataset()
raw = pd.read_csv(DATA_PATH, low_memory=False)

df = X.copy()
df["event_group"] = groups.values
df["class"] = y.map({0: "SPOOFING", 1: "JAMMING"}).values
df["fold"] = folds.values
df["rawx_timestamp"] = raw["rawx_timestamp"].values

critical = [
    "rawx_pr_min", "rawx_pr_mean", "rawx_pr_max",
    "rawx_pr_std", "rawx_cp_mean", "rawx_cp_std"
]

print("=" * 90)
print("1. KRITIK OZELLIKLERIN GENEL DAGILIMI")
print("=" * 90)

for col in critical:
    s = pd.to_numeric(X[col], errors="coerce")
    print(f"\n{col}")
    print(s.describe(percentiles=[.001, .01, .05, .5, .95, .99, .999]).to_string())
    print("Negatif değer:", int((s < 0).sum()))
    print("|değer| > 1e9:", int((s.abs() > 1e9).sum()))
    print("|değer| > 1e12:", int((s.abs() > 1e12).sum()))

print("\n" + "=" * 90)
print("2. GRUP BAZINDA ANORMAL DEGER SAYILARI")
print("=" * 90)

for col in critical:
    s = pd.to_numeric(X[col], errors="coerce")
    temp = pd.DataFrame({
        "group": groups.values,
        "class": y.map({0:"SPOOFING", 1:"JAMMING"}).values,
        "value": s.values
    })
    counts = temp.assign(
        extreme=temp["value"].abs() > 1e9,
        negative=temp["value"] < 0
    ).groupby(["group", "class"]).agg(
        total=("value", "size"),
        extreme_count=("extreme", "sum"),
        negative_count=("negative", "sum"),
        minimum=("value", "min"),
        maximum=("value", "max")
    )
    print(f"\n--- {col} ---")
    print(counts[counts["extreme_count"] > 0].to_string())

print("\n" + "=" * 90)
print("3. ANORMAL DEGER ICEREN SATIRLAR")
print("=" * 90)

mask = pd.Series(False, index=X.index)
for col in critical:
    mask |= pd.to_numeric(X[col], errors="coerce").abs() > 1e9

cols = [
    "rawx_timestamp", "event_group", "class", "fold",
    "rawx_pr_min", "rawx_pr_mean", "rawx_pr_max",
    "rawx_pr_std", "rawx_cp_mean", "rawx_cp_std"
]

print("Anormal satır sayısı:", int(mask.sum()))
print(df.loc[mask, cols].head(40).to_string(index=True))

print("\n" + "=" * 90)
print("4. HAM CSV'DE AYNI SATIRLAR")
print("=" * 90)

raw_cols = [
    "rawx_timestamp", "event_group",
    "rawx_pr_min", "rawx_pr_mean", "rawx_pr_max",
    "rawx_pr_std", "rawx_cp_mean", "rawx_cp_std"
]
raw_cols = [c for c in raw_cols if c in raw.columns]

print(raw.loc[mask, raw_cols].head(40).to_string(index=True))

print("\n" + "=" * 90)
print("5. LOADER KAYNAK KODU")
print("=" * 90)

loader_path = Path("../00_Common/data_loader.py")
print(loader_path.resolve())
print(loader_path.read_text(encoding="utf-8"))

print("\nDENETIM TAMAMLANDI. VERI DEGISTIRILMEDI.")
