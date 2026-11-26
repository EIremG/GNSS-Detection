from pathlib import Path
import pandas as pd
import numpy as np
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "zenodo_v3"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

FEATURES = [
    "agcCnt_01", "agcCnt_02",
    "antPower_01", "antPower_02",
    "jamInd_01", "jamInd_02",
    "magI_01", "magI_02",
    "magQ_01", "magQ_02",
    "noisePerMS_01", "noisePerMS_02",
    "ofsI_01", "ofsI_02",
    "ofsQ_01", "ofsQ_02",
]

def norm(x):
    return re.sub(r"[^a-z0-9]+", "", str(x).lower())

def find_col(df, candidates):
    lookup = {norm(c): c for c in df.columns}
    for candidate in candidates:
        if norm(candidate) in lookup:
            return lookup[norm(candidate)]
    for c in df.columns:
        nc = norm(c)
        if any(norm(x) in nc for x in candidates):
            return c
    return None

def classify(value):
    s = str(value).lower().replace("_", " ").replace("-", " ")
    s = s.replace("＋", "+")
    if ("jamming" in s or "jam" in s) and ("spoofing" in s or "spoof" in s):
        return "Jamming+Spoofing"
    if "spoofing" in s or "spoof" in s:
        return "Spoofing"
    if "jamming" in s or "jam" in s:
        return "Jamming"
    return None

def scenario_match(path, scenario):
    p = norm(str(path))
    s = norm(scenario)
    return bool(s and s in p)

# 1) Etiket raporunu bul
label_file = REPORTS / "jammertest_final_label_audit.csv"
if not label_file.exists():
    print("HATA: Etiket raporu bulunamadı:", label_file)
    sys.exit(1)

labels = pd.read_csv(label_file)
scenario_col = find_col(labels, ["scenario", "scenario_name", "folder", "name"])
label_col = find_col(labels, ["final_label", "label", "class", "attack_type", "scenario_type"])

print("\nETİKET RAPORU SÜTUNLARI:")
print(labels.columns.tolist())

if scenario_col is None or label_col is None:
    print("\nHATA: Senaryo veya sınıf sütunu otomatik belirlenemedi.")
    print("Rapor sütunlarını yukarıdaki listeden kontrol edip bana gönder.")
    sys.exit(1)

labels["_class"] = labels[label_col].apply(classify)
labels = labels[labels["_class"].notna()].copy()

print("\nSINIF DAĞILIMI (senaryo sayısı):")
print(labels["_class"].value_counts().to_string())

# 2) MON dosyalarını bul ve senaryo etiketleriyle eşleştir
mon_files = list(RAW.rglob("mon_rf.csv"))
if not mon_files:
    print("HATA: mon_rf.csv bulunamadı. RAW yolu:", RAW)
    sys.exit(1)

print(f"\nBulunan MON dosyası: {len(mon_files)}")

scenario_frames = []
unmatched = []

for file in mon_files:
    rel = str(file.relative_to(RAW))
    matched = labels[labels[scenario_col].apply(lambda x: scenario_match(rel, x))]

    if matched.empty:
        unmatched.append(rel)
        continue

    # En uzun eşleşme, daha spesifik senaryo adını tercih eder.
    row = matched.iloc[matched[scenario_col].astype(str).str.len().argmax()]
    scenario = str(row[scenario_col])
    attack_class = row["_class"]

    try:
        df = pd.read_csv(file, low_memory=False)
    except Exception as e:
        print("Okunamadı:", file, e)
        continue

    if "real_time" not in df.columns:
        print("real_time yok, atlandı:", rel)
        continue

    available = [c for c in FEATURES if c in df.columns]
    if not available:
        print("RF özelliği bulunamadı:", rel)
        continue

    data = df[available].copy()
    for c in available:
        data[c] = pd.to_numeric(data[c], errors="coerce")

    data["real_time"] = pd.to_datetime(df["real_time"], errors="coerce")
    data["scenario"] = scenario
    data["class"] = attack_class
    data["source_file"] = rel

    # Zamanı okunamayan satırları çıkar.
    data = data.dropna(subset=["real_time"])
    scenario_frames.append(data)

    print(f"{scenario}: {len(data)} kayıt | {attack_class}")

if not scenario_frames:
    print("\nHATA: Etiketlerle eşleşen hiçbir MON dosyası bulunamadı.")
    print("Eşleşmeyen ilk yollar:", unmatched[:10])
    sys.exit(1)

all_data = pd.concat(scenario_frames, ignore_index=True)

if unmatched:
    print("\nEtiket eşleşmesi bulunamayan dosyalar:")
    for x in unmatched[:20]:
        print(" -", x)

# 3) Kullanılan özellikler
numeric_features = [
    c for c in FEATURES
    if c in all_data.columns and all_data[c].notna().any()
]

# jamInd özellikleri ayrı grupta tutulur.
jam_features = [c for c in numeric_features if c.startswith("jamInd")]
rf_features = [c for c in numeric_features if c not in jam_features]

print("\nKullanılabilir RF özellikleri:", rf_features)
print("Ayrı değerlendirilecek jamInd özellikleri:", jam_features)

# 4) Eksik veri, benzersiz değer ve aykırı değer analizi
quality_rows = []

for scenario, group in all_data.groupby("scenario"):
    for feature in numeric_features:
        x = group[feature].dropna()
        if len(x) == 0:
            continue

        q1 = x.quantile(0.25)
        q3 = x.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = ((x < lower) | (x > upper)).sum()

        quality_rows.append({
            "scenario": scenario,
            "class": group["class"].iloc[0],
            "feature": feature,
            "record_count": len(group),
            "valid_count": len(x),
            "missing_count": group[feature].isna().sum(),
            "missing_pct": group[feature].isna().mean() * 100,
            "unique_count": x.nunique(),
            "mean": x.mean(),
            "std": x.std(),
            "median": x.median(),
            "q1": q1,
            "q3": q3,
            "min": x.min(),
            "max": x.max(),
            "iqr_outlier_count": int(outliers),
            "iqr_outlier_pct": outliers / len(x) * 100,
        })

quality = pd.DataFrame(quality_rows)
quality.to_csv(REPORTS / "all_scenarios_feature_quality.csv", index=False)

# 5) Sınıf bazında dağılım özeti
class_rows = []

for cls, group in all_data.groupby("class"):
    for feature in numeric_features:
        x = group[feature].dropna()
        if len(x) == 0:
            continue

        class_rows.append({
            "class": cls,
            "feature": feature,
            "record_count": len(group),
            "valid_count": len(x),
            "missing_pct": group[feature].isna().mean() * 100,
            "mean": x.mean(),
            "std": x.std(),
            "median": x.median(),
            "q1": x.quantile(0.25),
            "q3": x.quantile(0.75),
            "min": x.min(),
            "max": x.max(),
            "unique_count": x.nunique(),
        })

class_summary = pd.DataFrame(class_rows)
class_summary.to_csv(REPORTS / "all_scenarios_class_feature_summary.csv", index=False)

# 6) Senaryo bazında özellik korelasyonları
corr_rows = []

for scenario, group in all_data.groupby("scenario"):
    cols = [c for c in rf_features if group[c].nunique(dropna=True) > 1]
    if len(cols) < 2:
        continue

    corr = group[cols].corr(method="spearman")
    for i, f1 in enumerate(cols):
        for f2 in cols[i + 1:]:
            value = corr.loc[f1, f2]
            if pd.notna(value):
                corr_rows.append({
                    "scenario": scenario,
                    "class": group["class"].iloc[0],
                    "feature_1": f1,
                    "feature_2": f2,
                    "spearman": value,
                    "abs_spearman": abs(value),
                })

corr_df = pd.DataFrame(corr_rows)
corr_df.to_csv(REPORTS / "all_scenarios_feature_correlations.csv", index=False)

# 7) Sınıf bazında korelasyonlar
class_corr_rows = []

for cls, group in all_data.groupby("class"):
    cols = [c for c in rf_features if group[c].nunique(dropna=True) > 1]
    if len(cols) < 2:
        continue

    corr = group[cols].corr(method="spearman")
    for i, f1 in enumerate(cols):
        for f2 in cols[i + 1:]:
            value = corr.loc[f1, f2]
            if pd.notna(value):
                class_corr_rows.append({
                    "class": cls,
                    "feature_1": f1,
                    "feature_2": f2,
                    "spearman": value,
                    "abs_spearman": abs(value),
                })

pd.DataFrame(class_corr_rows).to_csv(
    REPORTS / "all_scenarios_class_correlations.csv", index=False
)

# 8) Konsol özeti
print("\n" + "=" * 65)
print("GENEL VERİ ÖZETİ")
print("=" * 65)
print("Toplam kayıt:", len(all_data))
print("Senaryo sayısı:", all_data["scenario"].nunique())
print("Sınıf sayısı:", all_data["class"].nunique())
print("\nSınıf başına kayıt:")
print(all_data.groupby("class").size().to_string())

print("\nSENARYO BAŞINA KAYIT:")
print(all_data.groupby(["class", "scenario"]).size().to_string())

print("\nÖZELLİK KALİTESİ: En yüksek eksik veri oranları")
missing_summary = (
    quality.groupby("feature")["missing_pct"]
    .mean()
    .sort_values(ascending=False)
)
print(missing_summary.round(2).to_string())

print("\nÖZELLİK KALİTESİ: Sabit veya çok az değişen sütunlar")
for feature in numeric_features:
    unique = all_data[feature].nunique(dropna=True)
    if unique <= 2:
        print(f"{feature}: {unique} benzersiz değer")

print("\nYÜKSEK ÖZELLİK KORELASYONLARI (|Spearman| >= 0.90)")
if not corr_df.empty:
    high = corr_df[corr_df["abs_spearman"] >= 0.90]
    if high.empty:
        print("Bu eşik üzerinde ilişki bulunmadı.")
    else:
        print(high.sort_values("abs_spearman", ascending=False).head(30).to_string(index=False))

print("\nJAMIND AYRI ÖZETİ")
if jam_features:
    for feature in jam_features:
        print(f"\n{feature}")
        print(all_data.groupby("class")[feature].agg(
            ["count", "mean", "median", "std"]
        ).round(3).to_string())

print("\nRAPORLAR:")
for name in [
    "all_scenarios_feature_quality.csv",
    "all_scenarios_class_feature_summary.csv",
    "all_scenarios_feature_correlations.csv",
    "all_scenarios_class_correlations.csv",
]:
    print(REPORTS / name)

print("\nANALİZ TAMAMLANDI.")
