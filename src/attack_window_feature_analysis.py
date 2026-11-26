from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "zenodo_v3"
REPORTS = ROOT / "reports"

LABEL_FILE = REPORTS / "jammertest_final_label_audit.csv"
INTERVAL_FILE = REPORTS / "jammertest_final_attack_intervals.csv"
AUDIT_FILE = REPORTS / "attack_scenario_record_audit_v2.csv"

FEATURES = [
    "agcCnt_01", "agcCnt_02",
    "antPower_01", "antPower_02",
    "jamInd_01", "jamInd_02",
    "jammingState_01", "jammingState_02",
    "magI_01", "magI_02",
    "magQ_01", "magQ_02",
    "noisePerMS_01", "noisePerMS_02",
    "ofsI_01", "ofsI_02",
    "ofsQ_01", "ofsQ_02"
]

# Ön kontroller
for f in [LABEL_FILE, INTERVAL_FILE, AUDIT_FILE]:
    if not f.exists():
        raise FileNotFoundError(f"Rapor bulunamadı: {f}")

labels = pd.read_csv(LABEL_FILE)
intervals = pd.read_csv(INTERVAL_FILE)
previous_audit = pd.read_csv(AUDIT_FILE)

intervals["attack_start"] = pd.to_datetime(
    intervals["attack_start"], errors="coerce"
)
intervals["attack_end"] = pd.to_datetime(
    intervals["attack_end"], errors="coerce"
)

if intervals[["attack_start", "attack_end"]].isna().any().any():
    raise ValueError("Saldırı zaman aralıklarında okunamayan tarih var.")

mon_files = list(RAW.rglob("mon_rf.csv"))

all_attack_data = []
scenario_quality = []
event_quality = []

for _, label in labels.iterrows():
    scenario = str(label["scenario"]).strip()
    category = str(label["category_folder"]).strip()
    class_name = str(label["info_standardized_class"]).strip()

    matches = [
        p for p in mon_files
        if p.parent.name.strip() == scenario
        and p.relative_to(RAW).parts[0].strip() == category
    ]

    if len(matches) != 1:
        raise RuntimeError(
            f"{scenario}: Tam klasör eşleşmesi sayısı {len(matches)}. "
            "Analiz durduruldu."
        )

    file = matches[0]
    df = pd.read_csv(file, low_memory=False)

    required = ["real_time"] + FEATURES
    missing_columns = [c for c in required if c not in df.columns]

    if missing_columns:
        raise ValueError(
            f"{scenario}: Eksik sütunlar: {missing_columns}"
        )

    df["real_time"] = pd.to_datetime(
        df["real_time"], errors="coerce"
    )
    df = df.dropna(subset=["real_time"]).copy()

    # Özellikleri sayısal formata dönüştür
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    scenario_intervals = intervals[
        intervals["scenario"].astype(str).str.strip() == scenario
    ]

    if scenario_intervals.empty:
        raise RuntimeError(
            f"{scenario}: Saldırı aralığı bulunamadı."
        )

    # Birden fazla saldırı aralığını tek maske ile birleştir.
    # Böylece örtüşen aralıklar kayıtları iki kez saymaz.
    attack_mask = pd.Series(False, index=df.index)

    for event_no, (_, event) in enumerate(
        scenario_intervals.iterrows(), start=1
    ):
        event_mask = df["real_time"].between(
            event["attack_start"],
            event["attack_end"],
            inclusive="both"
        )
        attack_mask |= event_mask

        event_quality.append({
            "scenario": scenario,
            "class": class_name,
            "event_number": event_no,
            "event": event.get("event", ""),
            "attack_start": event["attack_start"],
            "attack_end": event["attack_end"],
            "records": int(event_mask.sum())
        })

    attack_df = df.loc[attack_mask].copy()

    if attack_df.empty:
        raise RuntimeError(
            f"{scenario}: Saldırı penceresinde kayıt bulunamadı."
        )

    attack_df["scenario"] = scenario
    attack_df["class"] = class_name
    all_attack_data.append(attack_df)

    scenario_quality.append({
        "scenario": scenario,
        "class": class_name,
        "total_records": len(df),
        "attack_records": len(attack_df),
        "event_count": len(scenario_intervals),
        "first_attack_record": attack_df["real_time"].min(),
        "last_attack_record": attack_df["real_time"].max()
    })

data = pd.concat(all_attack_data, ignore_index=True)

# Önceki denetimle kayıt sayılarını karşılaştır
expected = previous_audit[
    previous_audit["status"] == "OK"
][["scenario", "attack_records"]].copy()

actual = (
    data.groupby("scenario")
    .size()
    .rename("actual_records")
    .reset_index()
)

comparison = expected.merge(actual, on="scenario", how="outer")
comparison["difference"] = (
    comparison["actual_records"] - comparison["attack_records"]
)

if comparison["difference"].isna().any() or (
    comparison["difference"] != 0
).any():
    raise RuntimeError(
        "Önceki saldırı kayıt denetimiyle uyuşmazlık var:\n"
        + comparison.to_string(index=False)
    )

if len(data) != 28614:
    raise RuntimeError(
        f"Beklenen toplam 28614 kayıt, bulunan {len(data)}."
    )

# 1. Özellik veri kalitesi
quality_rows = []

for col in FEATURES:
    s = data[col]
    quality_rows.append({
        "feature": col,
        "total_records": len(s),
        "missing_count": int(s.isna().sum()),
        "missing_pct": round(s.isna().mean() * 100, 5),
        "unique_values": int(s.nunique()),
        "mean": s.mean(),
        "std": s.std(),
        "min": s.min(),
        "median": s.median(),
        "max": s.max(),
        "constant": s.nunique(dropna=True) <= 1
    })

quality_df = pd.DataFrame(quality_rows)

# 2. Sınıf bazında özellik istatistikleri
class_rows = []

for class_name, group in data.groupby("class"):
    for col in FEATURES:
        s = group[col]
        class_rows.append({
            "class": class_name,
            "feature": col,
            "records": len(group),
            "valid_count": int(s.notna().sum()),
            "missing_count": int(s.isna().sum()),
            "mean": s.mean(),
            "std": s.std(),
            "median": s.median(),
            "q25": s.quantile(0.25),
            "q75": s.quantile(0.75),
            "min": s.min(),
            "max": s.max(),
            "unique_values": int(s.nunique())
        })

class_df = pd.DataFrame(class_rows)

# 3. Senaryo bazında özellik istatistikleri
scenario_rows = []

for (scenario, class_name), group in data.groupby(
    ["scenario", "class"]
):
    for col in FEATURES:
        s = group[col]
        scenario_rows.append({
            "scenario": scenario,
            "class": class_name,
            "feature": col,
            "records": len(group),
            "missing_count": int(s.isna().sum()),
            "mean": s.mean(),
            "std": s.std(),
            "median": s.median(),
            "q25": s.quantile(0.25),
            "q75": s.quantile(0.75),
            "min": s.min(),
            "max": s.max(),
            "unique_values": int(s.nunique())
        })

scenario_df = pd.DataFrame(scenario_rows)

# 4. Sınıf bazında korelasyon
correlation_rows = []

for class_name, group in data.groupby("class"):
    corr = group[FEATURES].corr(method="spearman")

    for feature_a in FEATURES:
        for feature_b in FEATURES:
            if feature_a < feature_b:
                value = corr.loc[feature_a, feature_b]
                correlation_rows.append({
                    "class": class_name,
                    "feature_1": feature_a,
                    "feature_2": feature_b,
                    "spearman_correlation": value,
                    "abs_correlation": abs(value) if pd.notna(value) else np.nan
                })

correlation_df = pd.DataFrame(correlation_rows)

# 5. AntPower ve jammingState özel denetimi
special_rows = []

for col in ["antPower_01", "antPower_02",
            "jammingState_01", "jammingState_02"]:
    for (class_name, scenario), group in data.groupby(
        ["class", "scenario"]
    ):
        s = group[col]
        values = sorted(s.dropna().unique().tolist())

        special_rows.append({
            "class": class_name,
            "scenario": scenario,
            "feature": col,
            "unique_count": len(values),
            "unique_values": str(values[:30]),
            "mean": s.mean(),
            "missing_count": int(s.isna().sum())
        })

special_df = pd.DataFrame(special_rows)

# 6. Sınıf başına kayıt sayıları
class_counts = (
    data.groupby("class")
    .agg(
        scenario_count=("scenario", "nunique"),
        attack_records=("real_time", "size")
    )
    .reset_index()
)

# Raporları kaydet
REPORTS.mkdir(exist_ok=True)

outputs = {
    "attack_window_feature_quality.csv": quality_df,
    "attack_window_class_feature_summary.csv": class_df,
    "attack_window_scenario_feature_summary.csv": scenario_df,
    "attack_window_feature_correlations.csv": correlation_df,
    "attack_window_special_features.csv": special_df,
    "attack_window_event_quality.csv": pd.DataFrame(event_quality),
    "attack_window_scenario_quality.csv": pd.DataFrame(scenario_quality),
    "attack_window_class_counts.csv": class_counts
}

for filename, frame in outputs.items():
    frame.to_csv(REPORTS / filename, index=False)

print("\n========== ANALİZ TAMAMLANDI ==========")
print("Toplam saldırı penceresi kaydı:", len(data))
print("\nSINIF DAĞILIMI")
print(class_counts.to_string(index=False))

print("\nÖZELLİK VERİ KALİTESİ")
print(
    quality_df[
        ["feature", "missing_count", "missing_pct",
         "unique_values", "constant"]
    ].to_string(index=False)
)

print("\nÖZEL ÖZELLİKLER")
print(special_df.to_string(index=False))

print("\nEN YÜKSEK KORELASYONLAR")
print(
    correlation_df.sort_values(
        "abs_correlation", ascending=False
    ).head(25).to_string(index=False)
)

print("\nOLUŞTURULAN RAPORLAR")
for filename in outputs:
    print(REPORTS / filename)
