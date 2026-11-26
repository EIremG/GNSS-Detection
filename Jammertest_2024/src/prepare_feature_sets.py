from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

quality_file = REPORTS / "attack_window_feature_quality.csv"
class_file = REPORTS / "attack_window_class_feature_summary.csv"
scenario_file = REPORTS / "attack_window_scenario_feature_summary.csv"

quality = pd.read_csv(quality_file)
class_summary = pd.read_csv(class_file)
scenario_summary = pd.read_csv(scenario_file)

# Orijinal özellikler: tüm 18 sütun
original_features = quality["feature"].tolist()

# Sabit olmayan özellikler: yalnızca model girdisi için aday küme
variable_features = quality.loc[
    ~quality["constant"].astype(bool), "feature"
].tolist()

constant_features = quality.loc[
    quality["constant"].astype(bool), "feature"
].tolist()

# Eksik değer raporu
missing = quality[
    ["feature", "total_records", "missing_count", "missing_pct"]
].copy()

missing.to_csv(
    REPORTS / "feature_missing_value_audit.csv",
    index=False
)

# Özellik kümesi tanımı
feature_sets = {
    "Group_A_All_Original_Features": original_features,
    "Group_B_Nonconstant_Features": variable_features
}

with open(
    REPORTS / "feature_sets.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(feature_sets, f, ensure_ascii=False, indent=4)

# Sabit özelliklerin gerekçeli listesi
constant_report = quality.loc[
    quality["constant"],
    ["feature", "unique_values", "mean", "missing_count"]
].copy()

constant_report["decision"] = "Model girdisi dışında tutulacak"
constant_report["reason"] = (
    "Saldırı penceresindeki tüm geçerli değerler sabit"
)

constant_report.to_csv(
    REPORTS / "constant_feature_decisions.csv",
    index=False
)

# Sınıf ve senaryo özetleri korunarak tekrar kaydedilmez;
# yalnızca özellik kümesi bilgileri raporlanır.
summary = pd.DataFrame([
    {
        "feature_set": "A - Tüm orijinal özellikler",
        "feature_count": len(original_features),
        "features": ", ".join(original_features)
    },
    {
        "feature_set": "B - Sabit olmayan özellikler",
        "feature_count": len(variable_features),
        "features": ", ".join(variable_features)
    }
])

summary.to_csv(
    REPORTS / "feature_set_comparison_plan.csv",
    index=False
)

print("\n===== ÖZELLİK KÜMELERİ HAZIR =====")
print("\nGRUP A:", len(original_features))
for x in original_features:
    print(" -", x)

print("\nGRUP B:", len(variable_features))
for x in variable_features:
    print(" -", x)

print("\nSABİT ÖZELLİKLER:", len(constant_features))
for x in constant_features:
    print(" -", x)

print("\n===== EKSİK DEĞER DENETİMİ =====")
print(missing.to_string(index=False))

print("\nHam veri dosyalarında hiçbir değişiklik yapılmadı.")
print("\nOluşturulan raporlar:")
for name in [
    "feature_missing_value_audit.csv",
    "constant_feature_decisions.csv",
    "feature_set_comparison_plan.csv",
    "feature_sets.json"
]:
    print(REPORTS / name)
