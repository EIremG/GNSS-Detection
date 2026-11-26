
from pathlib import Path
import pandas as pd

ROOT = Path("data/raw/zenodo_v3")
OUTPUT = Path("reports/jamming_flag_audit.csv")

TARGET_SCENARIOS = {
    "1.10.4", "1.10.6", "1.11.7",
    "1.11.8", "custom 1", "custom 2"
}

flag_columns = [
    "jamInd_01", "jamInd_02",
    "jammingState_01", "jammingState_02"
]

results = []

files = list(ROOT.rglob("mon_rf.csv"))

print(f"Bulunan MON dosyası: {len(files)}")

for file in files:
    scenario = file.parent.name

    if scenario not in TARGET_SCENARIOS:
        continue

    try:
        df = pd.read_csv(file, low_memory=False)

        for col in flag_columns:
            if col not in df.columns:
                continue

            values = df[col]
            counts = values.value_counts(dropna=False)

            results.append({
                "scenario": scenario,
                "column": col,
                "total_rows": len(df),
                "missing": int(values.isna().sum()),
                "unique_values": str(values.dropna().unique()[:20]),
                "value_distribution": str(counts.head(10).to_dict())
            })

        print(f"İncelendi: {scenario}")

    except Exception as e:
        print(f"HATA: {scenario} - {e}")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

result_df = pd.DataFrame(results)
result_df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("\n--- SONUÇ ---")
print(result_df.to_string(index=False))
print(f"\nRapor kaydedildi: {OUTPUT}")
