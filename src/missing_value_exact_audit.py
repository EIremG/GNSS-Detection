from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "zenodo_v3"
REPORTS = ROOT / "reports"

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

scenario_file = REPORTS / "attack_scenario_record_audit_v2.csv"
interval_file = REPORTS / "jammertest_final_attack_intervals.csv"

scenarios = pd.read_csv(scenario_file)
intervals = pd.read_csv(interval_file)

intervals["attack_start"] = pd.to_datetime(intervals["attack_start"], errors="coerce")
intervals["attack_end"] = pd.to_datetime(intervals["attack_end"], errors="coerce")

missing_details = []
scenario_results = []
class_totals = {}
feature_totals = {feature: 0 for feature in FEATURES}

print("\n========== HAM VERİ ÜZERİNDE EKSİK DEĞER DENETİMİ ==========")

for _, scenario_row in scenarios.iterrows():
    scenario = str(scenario_row["scenario"])
    class_name = str(scenario_row["class"])
    relative_file = str(scenario_row["mon_file"]).replace("\\", "/")
    mon_path = RAW / Path(relative_file)

    if not mon_path.exists():
        print(f"\nDOSYA BULUNAMADI: {mon_path}")
        continue

    category = Path(relative_file).parts[0]

    matching = intervals[
        (intervals["scenario"].astype(str) == scenario) &
        (intervals["category"].astype(str) == category)
    ].copy()

    if matching.empty:
        scenario_only = intervals[
            intervals["scenario"].astype(str) == scenario
        ].copy()

        if scenario_only["category"].nunique() == 1:
            matching = scenario_only
        else:
            print(f"\nARALIK EŞLEŞMEDİ: {category} / {scenario}")
            continue

    df = pd.read_csv(mon_path)

    missing_columns = [c for c in FEATURES if c not in df.columns]
    if missing_columns:
        print(f"\nEKSİK SÜTUN: {scenario}: {missing_columns}")
        continue

    df["real_time"] = pd.to_datetime(df["real_time"], errors="coerce")
    attack_mask = pd.Series(False, index=df.index)

    for _, event in matching.iterrows():
        start = event["attack_start"]
        end = event["attack_end"]

        if pd.isna(start) or pd.isna(end):
            continue

        attack_mask |= (
            (df["real_time"] >= start) &
            (df["real_time"] <= end)
        )

    attack_df = df.loc[attack_mask].copy()
    expected = int(scenario_row["attack_records"])
    actual = len(attack_df)

    missing_matrix = attack_df[FEATURES].isna()
    missing_rows = missing_matrix.any(axis=1)
    missing_cell_count = int(missing_matrix.sum().sum())

    for feature in FEATURES:
        feature_totals[feature] += int(missing_matrix[feature].sum())

    for idx in attack_df.index[missing_rows]:
        row = attack_df.loc[idx]
        missing_features = [
            feature for feature in FEATURES
            if pd.isna(row[feature])
        ]

        missing_details.append({
            "category": category,
            "scenario": scenario,
            "class": class_name,
            "dataframe_index": int(idx),
            "csv_line_number": int(idx) + 2,
            "real_time": row["real_time"],
            "missing_feature_count": len(missing_features),
            "missing_features": ", ".join(missing_features)
        })

    scenario_results.append({
        "category": category,
        "scenario": scenario,
        "class": class_name,
        "expected_attack_records": expected,
        "recalculated_attack_records": actual,
        "record_count_match": actual == expected,
        "missing_rows": int(missing_rows.sum()),
        "missing_cells": missing_cell_count
    })

    class_totals.setdefault(class_name, {
        "records": 0,
        "missing_rows_by_scenario": 0,
        "missing_cells": 0
    })

    class_totals[class_name]["records"] += actual
    class_totals[class_name]["missing_rows_by_scenario"] += int(missing_rows.sum())
    class_totals[class_name]["missing_cells"] += missing_cell_count

    if missing_cell_count:
        print(
            f"\nEKSİK BULUNDU | {class_name} | {scenario} | "
            f"satır: {int(missing_rows.sum())} | hücre: {missing_cell_count}"
        )

# Raporları oluştur
details_df = pd.DataFrame(missing_details)
scenario_df = pd.DataFrame(scenario_results)

feature_df = pd.DataFrame([
    {
        "feature": feature,
        "missing_cells": count
    }
    for feature, count in feature_totals.items()
])

class_df = pd.DataFrame([
    {
        "class": class_name,
        **values
    }
    for class_name, values in class_totals.items()
])

details_path = REPORTS / "missing_value_exact_details.csv"
scenario_path = REPORTS / "missing_value_exact_by_scenario.csv"
feature_path = REPORTS / "missing_value_exact_by_feature.csv"
class_path = REPORTS / "missing_value_exact_by_class.csv"

details_df.to_csv(details_path, index=False, encoding="utf-8-sig")
scenario_df.to_csv(scenario_path, index=False, encoding="utf-8-sig")
feature_df.to_csv(feature_path, index=False, encoding="utf-8-sig")
class_df.to_csv(class_path, index=False, encoding="utf-8-sig")

print("\n========== GENEL SONUÇ ==========")
print("İşlenen senaryo sayısı:", len(scenario_df))
print("Toplam yeniden hesaplanan saldırı kaydı:",
      int(scenario_df["recalculated_attack_records"].sum()) if not scenario_df.empty else 0)
print("Toplam eksik satır:", len(details_df))
print("Toplam eksik hücre:", int(feature_df["missing_cells"].sum()))

print("\n--- Özellik bazında eksikler ---")
print(feature_df.to_string(index=False))

print("\n--- Sınıf bazında eksikler ---")
print(class_df.to_string(index=False))

print("\n--- Senaryo bazında eksikler ---")
if not scenario_df.empty:
    print(
        scenario_df[scenario_df["missing_cells"] > 0].to_string(index=False)
        if (scenario_df["missing_cells"] > 0).any()
        else "Eksik değer bulunan senaryo yok."
    )

print("\n--- Saldırı kaydı sayısı karşılaştırması ---")
if not scenario_df.empty:
    mismatches = scenario_df[~scenario_df["record_count_match"]]
    if mismatches.empty:
        print("Tüm senaryolarda kayıt sayıları önceki denetimle eşleşiyor.")
    else:
        print(mismatches.to_string(index=False))

print("\nOluşturulan raporlar:")
print(details_path)
print(scenario_path)
print(feature_path)
print(class_path)
print("\nDenetim tamamlandı. Ham veri dosyaları değiştirilmedi.")
