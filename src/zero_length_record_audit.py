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

scenarios = pd.read_csv(REPORTS / "attack_scenario_record_audit_v2.csv")
rows = []

for _, s in scenarios.iterrows():
    scenario = str(s["scenario"])
    class_name = str(s["class"])
    relative = str(s["mon_file"]).replace("\\", "/")
    path = RAW / Path(relative)

    if not path.exists():
        print("DOSYA BULUNAMADI:", path)
        continue

    df = pd.read_csv(path)
    if "length" not in df.columns:
        print("length sütunu yok:", scenario)
        continue

    feature_missing = df[FEATURES].isna()
    all_features_missing = feature_missing.all(axis=1)
    any_features_missing = feature_missing.any(axis=1)
    zero_length = pd.to_numeric(df["length"], errors="coerce").eq(0)

    rows.append({
        "scenario": scenario,
        "class": class_name,
        "total_records": len(df),
        "zero_length_records": int(zero_length.sum()),
        "all_18_features_missing": int(all_features_missing.sum()),
        "any_feature_missing": int(any_features_missing.sum()),
        "zero_length_and_all_features_missing": int((zero_length & all_features_missing).sum()),
        "zero_length_with_some_feature_present": int((zero_length & ~all_features_missing).sum()),
        "all_features_missing_but_nonzero_length": int((all_features_missing & ~zero_length).sum())
    })

    if zero_length.any():
        print(f"\n--- {scenario} | {class_name} ---")
        selected = df.loc[zero_length, [
            "real_time", "length", "msg_cls", "msg_id", "msgmode",
            "matched_iTOW"
        ]].copy()
        selected.insert(0, "dataframe_index", selected.index)
        print(selected.to_string(index=False))

result = pd.DataFrame(rows)
out = REPORTS / "zero_length_record_audit.csv"
result.to_csv(out, index=False, encoding="utf-8-sig")

print("\n========== TOPLU SONUÇ ==========")
print(result.to_string(index=False))

print("\nTOPLAM")
for col in [
    "total_records",
    "zero_length_records",
    "all_18_features_missing",
    "any_feature_missing",
    "zero_length_and_all_features_missing",
    "zero_length_with_some_feature_present",
    "all_features_missing_but_nonzero_length"
]:
    print(f"{col}: {int(result[col].sum())}")

print("\nRapor:", out)
print("Ham dosyalarda değişiklik yapılmadı.")
