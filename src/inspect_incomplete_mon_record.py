from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
RAW = ROOT / "data" / "raw" / "zenodo_v3"

details = pd.read_csv(REPORTS / "missing_value_exact_details.csv")
scenarios = pd.read_csv(REPORTS / "attack_scenario_record_audit_v2.csv")

target = details[
    (details["scenario"].astype(str) == "2.1.1") &
    (details["class"].astype(str) == "SPOOFING")
]

if target.empty:
    raise SystemExit("2.1.1 senaryosu için eksik kayıt bulunamadı.")

record = target.iloc[0]
scenario_info = scenarios[
    scenarios["scenario"].astype(str) == "2.1.1"
].iloc[0]

relative_path = str(scenario_info["mon_file"]).replace("\\", "/")
file_path = RAW / Path(relative_path)

print("\n========== EKSİK MON KAYDI ==========")
print("Senaryo:", record["scenario"])
print("Sınıf:", record["class"])
print("Dosya:", file_path)
print("DataFrame index:", int(record["dataframe_index"]))
print("CSV satır numarası:", int(record["csv_line_number"]))
print("Zaman:", record["real_time"])
print("Eksik özellikler:", record["missing_features"])

df = pd.read_csv(file_path)
idx = int(record["dataframe_index"])

start = max(0, idx - 2)
end = min(len(df), idx + 3)

print("\nDosyadaki toplam kayıt:", len(df))
print("Gösterilen aralık:", start, "-", end - 1)

columns = list(df.columns)
view = df.iloc[start:end].copy()
view.insert(0, "dataframe_index", view.index)

print("\n--- Önceki 2, eksik satır ve sonraki 2 kayıt ---")
print(view.to_string(index=False))

print("\n--- Eksik satırdaki dolu/boş sütun denetimi ---")
row = df.iloc[idx]
for col in columns:
    value = row[col]
    status = "MISSING" if pd.isna(value) else "DOLU"
    print(f"{col}: {status} | {value}")

print("\n--- Eksik satırın özellik alanları ---")
feature_cols = [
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
print(row[feature_cols].to_string())

print("\nDenetim tamamlandı. Ham dosyada değişiklik yapılmadı.")
