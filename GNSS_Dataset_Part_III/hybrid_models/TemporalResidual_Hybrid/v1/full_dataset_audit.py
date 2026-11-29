import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path("../00_Common").resolve()))
from data_loader import load_dataset, DATA_PATH

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 150)
pd.set_option("display.float_format", lambda x: f"{x:.6g}")

print("=" * 100)
print("GNSS DATASET - KAPSAMLI HAM VERI VE OZELLIK DENETIMI")
print("=" * 100)

# ---------------------------------------------------------
# 1. HAM CSV VE MODEL VERISINI YUKLE
# ---------------------------------------------------------
raw = pd.read_csv(DATA_PATH, low_memory=False)
X, y, groups, folds = load_dataset()

df = raw.copy()
df["_class"] = y.map({0: "SPOOFING", 1: "JAMMING"}).values
df["_group"] = groups.values
df["_fold"] = folds.values

feature_cols = list(X.columns)
numeric = df[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

print("\n[1] DOSYA VE VERI OZETI")
print("Dosya:", DATA_PATH)
print("Ham CSV boyutu:", raw.shape)
print("Model matrisi:", X.shape)
print("Model ozellik sayisi:", len(feature_cols))
print("Sayisal model ozelligi:", len(numeric))
print("Siniflar:", y.value_counts().to_dict())
print("Grup sayisi:", groups.nunique())
print("Fold sayisi:", sorted(pd.Series(folds).dropna().unique().tolist()))

print("\nHam CSV sutunlari:")
print(raw.columns.tolist())

print("\nModelde kullanilan ozellikler:")
print(feature_cols)

# ---------------------------------------------------------
# 2. HAM VERI TIPLERI VE EKSIKLIK
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[2] HAM CSV VERI TIPLERI VE EKSIK DEGERLER")
print("=" * 100)

print("\nVeri tipleri:")
print(raw.dtypes.to_string())

missing = raw.isna().sum()
missing = missing[missing > 0].sort_values(ascending=False)
print("\nEksik deger bulunan ham CSV sutunlari:")
print(missing.to_string() if len(missing) else "Eksik deger yok.")

print("\nModel ozelliklerindeki eksik degerler:")
print(X.isna().sum()[X.isna().sum() > 0].to_string())

print("\nModel ozelliklerindeki sonsuz degerler:")
inf_counts = pd.Series(
    np.isinf(X.select_dtypes(include=[np.number])).sum(),
    index=X.select_dtypes(include=[np.number]).columns
)
print(inf_counts[inf_counts > 0].to_string() if (inf_counts > 0).any() else "Sonsuz deger yok.")

# ---------------------------------------------------------
# 3. SINIF VE GRUP DAGILIMI
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[3] SINIF, GRUP VE FOLD DAGILIMI")
print("=" * 100)

print("\nSinif dagilimi:")
print(df["_class"].value_counts(dropna=False).to_string())

print("\nSinif yuzdeleri:")
print((df["_class"].value_counts(normalize=True) * 100).round(2).to_string())

print("\nGrup bazinda satir sayisi, sinif ve fold:")
group_summary = df.groupby("_group").agg(
    row_count=("_group", "size"),
    class_count=("_class", "nunique"),
    class_name=("_class", "first"),
    fold_count=("_fold", "nunique"),
    fold=("_fold", "first")
).sort_values(["class_name", "row_count"])
print(group_summary.to_string())

print("\nFold x sinif satir sayilari:")
print(pd.crosstab(df["_fold"], df["_class"]).to_string())

print("\nGrup x fold:")
print(pd.crosstab(df["_group"], df["_fold"]).to_string())

print("\nGrup icinde birden fazla sinif bulunanlar:")
print(group_summary[group_summary["class_count"] > 1].to_string())

print("\nBirden fazla fold'a dagilan gruplar:")
print(group_summary[group_summary["fold_count"] > 1].to_string())

# ---------------------------------------------------------
# 4. HAM SAYISAL OZELLIKLERIN TAM DAGILIMI
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[4] OZELLIKLERIN GENEL ISTATISTIKLERI")
print("=" * 100)

desc = X[numeric].describe(
    percentiles=[.01, .05, .10, .25, .50, .75, .90, .95, .99]
).T

desc["missing"] = X[numeric].isna().sum()
desc["infinite"] = np.isinf(X[numeric]).sum()
desc["unique"] = X[numeric].nunique(dropna=True)
desc["zero_count"] = (X[numeric] == 0).sum()
desc["negative_count"] = (X[numeric] < 0).sum()

print(desc.to_string())

# ---------------------------------------------------------
# 5. SINIF BAZINDA OZELLIK DAGILIMI
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[5] SPOOFING VE JAMMING OZELLIK DAGILIMLARI")
print("=" * 100)

for class_name in ["SPOOFING", "JAMMING"]:
    subset = df[df["_class"] == class_name]
    print(f"\n--- {class_name} | {len(subset)} SATIR ---")
    print(subset[numeric].describe(
        percentiles=[.50, .90, .95, .99]
    ).T.to_string())

# ---------------------------------------------------------
# 6. AYKIRI VE ASIRI BUYUK DEGERLER
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[6] IQR YONTEMIYLE AYKIRI DEGER TARAMASI")
print("=" * 100)

outlier_rows = []

for col in numeric:
    s = X[col].replace([np.inf, -np.inf], np.nan).dropna()
    if len(s) < 4 or s.nunique() < 2:
        continue

    q1 = s.quantile(.25)
    q3 = s.quantile(.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = ((s < lower) | (s > upper)).sum()

    outlier_rows.append({
        "feature": col,
        "outlier_count": int(count),
        "outlier_percent": round(count / len(s) * 100, 3),
        "lower_bound": lower,
        "upper_bound": upper,
        "minimum": s.min(),
        "maximum": s.max()
    })

outlier_df = pd.DataFrame(outlier_rows)
if not outlier_df.empty:
    print(outlier_df.sort_values("outlier_percent", ascending=False).to_string(index=False))

# ---------------------------------------------------------
# 7. EN BUYUK DEGERLERIN HANGI GRUPLARDA OLDUGU
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[7] EN BUYUK DEGERLER VE KAYNAK GRUPLAR")
print("=" * 100)

important_cols = [
    "rawx_pr_mean", "rawx_pr_max", "rawx_cp_mean",
    "rawx_cp_std", "rawx_pr_std", "rawx_cno_max",
    "nav_prRes_mean", "nav_prRes_max",
    "span1_max", "span2_max"
]
important_cols = [c for c in important_cols if c in X.columns]

for col in important_cols:
    print(f"\n--- {col}: EN BUYUK 10 SATIR ---")
    temp = df[[col, "_class", "_group", "_fold"]].copy()
    print(temp.sort_values(col, ascending=False).head(10).to_string(index=False))

print("\nGrup bazinda kritik ozellik maksimumlari:")
if important_cols:
    print(df.groupby(["_group", "_class"])[important_cols].max().to_string())

# ---------------------------------------------------------
# 8. GRUP BAZINDA MEDYAN VE DAGILIM
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[8] OLAY GRUBU BAZINDA OZELLIK MEDYANLARI")
print("=" * 100)

group_features = [
    "span1_mean", "span1_std", "span1_median",
    "span2_mean", "span2_std", "span2_median",
    "rawx_cno_mean", "rawx_cno_std", "rawx_cno_max",
    "rawx_pr_mean", "rawx_pr_max", "rawx_cp_mean",
    "nav_prRes_mean", "nav_prRes_std"
]
group_features = [c for c in group_features if c in X.columns]

group_medians = df.groupby(["_group", "_class", "_fold"])[group_features].median()
print(group_medians.to_string())

# ---------------------------------------------------------
# 9. SABIT, TEKRAR EDEN VE KORELASYONLU OZELLIKLER
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[9] SABIT, TEKRAR EDEN VE YUKSEK KORELASYONLU OZELLIKLER")
print("=" * 100)

constant_cols = [c for c in numeric if X[c].nunique(dropna=True) <= 1]
print("\nSabit ozellikler:")
print(constant_cols if constant_cols else "Yok")

duplicate_cols = X[numeric].T[X[numeric].T.duplicated()].index.tolist()
print("\nTamamen ayni olan tekrar ozellikler:")
print(duplicate_cols if duplicate_cols else "Yok")

corr = X[numeric].corr(method="spearman").abs()
upper_triangle = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
high_corr = upper_triangle.stack()
high_corr = high_corr[high_corr >= .95].sort_values(ascending=False)

print("\nSpearman korelasyonu >= 0.95 olan ciftler:")
print(high_corr.to_string() if len(high_corr) else "Yok")

# ---------------------------------------------------------
# 10. SINIFLAR ARASI ETKI BUYUKLUGU
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[10] COHEN D - SINIFLAR ARASI KESIFSEL FARK")
print("=" * 100)

effect_rows = []

for col in numeric:
    a = X.loc[y == 0, col].dropna().astype(float)
    b = X.loc[y == 1, col].dropna().astype(float)

    if len(a) < 2 or len(b) < 2:
        continue

    pooled_var = (
        (len(a)-1) * a.var() + (len(b)-1) * b.var()
    ) / (len(a) + len(b) - 2)

    d = (b.mean() - a.mean()) / np.sqrt(pooled_var) if pooled_var > 0 else 0

    effect_rows.append({
        "feature": col,
        "spoofing_mean": a.mean(),
        "jamming_mean": b.mean(),
        "cohen_d": d,
        "abs_cohen_d": abs(d)
    })

effects = pd.DataFrame(effect_rows).sort_values("abs_cohen_d", ascending=False)
print(effects.to_string(index=False))

# ---------------------------------------------------------
# 11. ZAMAN DAMGASI VE ORNEK ARALIKLARI
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[11] ZAMAN DAMGASI VE ZAMAN SERISI KONTROLU")
print("=" * 100)

timestamp_cols = [
    c for c in raw.columns
    if "timestamp" in c.lower() or "time" in c.lower()
]

print("Zaman sutunlari:", timestamp_cols)

for col in timestamp_cols:
    print(f"\n--- {col} ---")
    ts = pd.to_datetime(raw[col], errors="coerce")
    print("Eksik/gecersiz:", ts.isna().sum())
    print("Ilk:", ts.min())
    print("Son:", ts.max())

    if "_group" in df.columns:
        time_df = pd.DataFrame({
            "group": groups.values,
            "timestamp": ts
        })

        for group_name, part in time_df.groupby("group"):
            valid = part["timestamp"].dropna()
            if len(valid) > 1:
                diffs = valid.sort_values().diff().dt.total_seconds().dropna()
                print(
                    group_name,
                    "| satir:", len(part),
                    "| min aralik:", diffs.min(),
                    "| medyan aralik:", diffs.median(),
                    "| max aralik:", diffs.max()
                )

# ---------------------------------------------------------
# 12. AYNI SATIRLAR VE AYNI OZELLIK VEKTORLERI
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[12] TEKRAR EDEN SATIR VE OZELLIK VEKTORU KONTROLU")
print("=" * 100)

print("Ham CSV tam tekrar satir:", int(raw.duplicated().sum()))
print("Model ozelliklerinde ayni satir:", int(X.duplicated().sum()))

feature_duplicate = X.duplicated(keep=False)
if feature_duplicate.any():
    print("\nAyni ozellik vektorune sahip satirlarin sinif dagilimi:")
    print(pd.DataFrame({
        "class": df.loc[feature_duplicate, "_class"],
        "group": df.loc[feature_duplicate, "_group"]
    }).value_counts().head(30).to_string())

# ---------------------------------------------------------
# 13. METADATA VE ETIKET KONTROLU
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[13] ETIKET VE METADATA KONTROLU")
print("=" * 100)

metadata_cols = [
    c for c in raw.columns
    if any(k in c.lower() for k in [
        "label", "class", "fold", "group", "zip", "timestamp"
    ])
]

print("Metadata/etiket/zaman sutunlari:")
print(metadata_cols)

for col in metadata_cols:
    print(f"\n{col}:")
    print(raw[col].value_counts(dropna=False).head(30).to_string())

if "label_source" in raw.columns and "final_label" in raw.columns:
    print("\nEtiket kaynagi x final etiket:")
    print(pd.crosstab(raw["label_source"], raw["final_label"]).to_string())

# ---------------------------------------------------------
# 14. OZELLIKLERIN FOLD BAZINDA SINIF DAGILIMI
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[14] FOLD BAZINDA OZELLIK DAGILIMI")
print("=" * 100)

fold_features = [
    "span2_q3", "span2_mean", "span2_q1", "span2_std",
    "rawx_cno_max", "rawx_cno_std",
    "span1_median", "nav_cno_std",
    "rawx_pr_mean", "rawx_pr_max", "rawx_cp_mean"
]
fold_features = [c for c in fold_features if c in X.columns]

for fold in sorted(df["_fold"].dropna().unique()):
    print(f"\n--- FOLD {fold} ---")
    part = df[df["_fold"] == fold]
    print(part.groupby("_class")[fold_features].agg(["mean", "median", "std"]).to_string())

# ---------------------------------------------------------
# 15. HAM VERI VE MODEL MATRISI SATIR ESLESMESI
# ---------------------------------------------------------
print("\n" + "=" * 100)
print("[15] SATIR ESLESMESI VE SON KONTROLLER")
print("=" * 100)

print("Ham CSV satir sayisi:", len(raw))
print("Model X satir sayisi:", len(X))
print("Etiket sayisi:", len(y))
print("Grup sayisi (satir):", len(groups))
print("Fold sayisi (satir):", len(folds))

print("Satir sayilari uyumlu:",
      len(raw) == len(X) == len(y) == len(groups) == len(folds))

print("\n" + "=" * 100)
print("DENETIM TAMAMLANDI - HICBIR DOSYA DEGISTIRILMEDI")
print("=" * 100)
