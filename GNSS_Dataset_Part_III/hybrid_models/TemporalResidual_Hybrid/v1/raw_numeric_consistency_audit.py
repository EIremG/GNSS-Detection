import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path("../00_Common").resolve()))
from data_loader import load_dataset, DATA_PATH

raw = pd.read_csv(DATA_PATH, low_memory=False)
X, y, groups, folds = load_dataset()

print("=" * 90)
print("1. LOAD_DATASET SONRASI TUM OZELLIK VERI TIPLERI")
print("=" * 90)

print(X.dtypes.to_string())

non_numeric = X.select_dtypes(exclude=[np.number]).columns.tolist()
print("\nSayisal olmayan ozellik sayisi:", len(non_numeric))
print("Sayisal olmayan ozellikler:", non_numeric)

for col in non_numeric:
    print(f"\n{col} - ilk 10 deger:")
    print(X[col].head(10).map(repr).to_string())

print("\n" + "=" * 90)
print("2. HAM CSV'DEKI DEGERLERIN ORIJINAL YAZIMI")
print("=" * 90)

check_cols = [
    "rawx_pr_mean", "rawx_pr_max", "rawx_pr_min",
    "rawx_cp_mean", "rawx_cp_std",
    "rawx_pr_std", "span1_mean", "span2_mean"
]

for col in check_cols:
    if col not in raw.columns:
        continue

    print(f"\n--- {col} ---")
    print("Ham veri tipi:", raw[col].dtype)
    print("Ham ilk 10 deger:")
    print(raw[col].head(10).map(repr).to_string())

    s = raw[col].dropna().astype(str)
    print("Virgul iceren deger sayisi:", s.str.contains(",", regex=False).sum())
    print("Nokta iceren deger sayisi:", s.str.contains(".", regex=False).sum())

print("\n" + "=" * 90)
print("3. RAWX MEAN / MAX / MIN TUTARLILIK KONTROLU")
print("=" * 90)

triples = [
    ("rawx_pr_min", "rawx_pr_mean", "rawx_pr_max"),
    ("rawx_do_min", "rawx_do_mean", "rawx_do_max"),
    ("rawx_cno_min", "rawx_cno_mean", "rawx_cno_max"),
]

for low, mean, high in triples:
    if not all(c in X.columns for c in [low, mean, high]):
        continue

    print(f"\n--- {low} <= {mean} <= {high} ---")

    try:
        a = pd.to_numeric(X[low], errors="coerce")
        b = pd.to_numeric(X[mean], errors="coerce")
        c = pd.to_numeric(X[high], errors="coerce")

        valid = a.notna() & b.notna() & c.notna()
        invalid = valid & ((a > b) | (b > c) | (a > c))

        print("Kontrol edilebilir satir:", int(valid.sum()))
        print("Tutarsiz satir:", int(invalid.sum()))

        if invalid.any():
            result = pd.DataFrame({
                "min": a[invalid],
                "mean": b[invalid],
                "max": c[invalid],
                "class": y[invalid].map({0:"SPOOFING", 1:"JAMMING"}),
                "group": groups[invalid],
                "fold": folds[invalid]
            })
            print(result.head(20).to_string())

    except Exception as e:
        print("Kontrol hatasi:", repr(e))

print("\n" + "=" * 90)
print("4. KRITIK OZELLIKLERIN GRUP BAZINDA MEDYANLARI")
print("=" * 90)

critical = [
    "rawx_pr_min", "rawx_pr_mean", "rawx_pr_max",
    "rawx_cp_mean", "rawx_cp_std", "rawx_pr_std"
]

critical = [c for c in critical if c in X.columns]

temp = X[critical].copy()
for col in critical:
    temp[col] = pd.to_numeric(temp[col], errors="coerce")

temp["_group"] = groups.values
temp["_class"] = y.map({0:"SPOOFING", 1:"JAMMING"}).values

print(temp.groupby(["_group", "_class"])[critical].agg(
    ["min", "median", "max"]
).to_string())

print("\n" + "=" * 90)
print("5. HAM CSV VE LOADER SAYISAL DONUSUM KARSILASTIRMASI")
print("=" * 90)

for col in check_cols:
    if col not in raw.columns or col not in X.columns:
        continue

    raw_s = raw[col].dropna().astype(str).head(5).tolist()
    loader_s = X[col].head(5).tolist()

    print(f"\n{col}")
    print("CSV:", raw_s)
    print("Loader:", loader_s)

print("\nDENETIM TAMAMLANDI. HICBIR VERI DEGISTIRILMEDI.")
