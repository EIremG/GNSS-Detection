from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "zenodo_v3"
REPORTS = ROOT / "reports"

scenarios = pd.read_csv(REPORTS / "attack_scenario_record_audit_v2.csv")
intervals = pd.read_csv(REPORTS / "jammertest_final_attack_intervals.csv")

intervals["attack_start"] = pd.to_datetime(intervals["attack_start"], errors="coerce")
intervals["attack_end"] = pd.to_datetime(intervals["attack_end"], errors="coerce")

targets = {"2.2.3,2.3.3", "2.1.1"}
results = []

for _, s in scenarios[scenarios["scenario"].astype(str).isin(targets)].iterrows():
    scenario = str(s["scenario"])
    category = Path(str(s["mon_file"]).replace("\\", "/")).parts[0]
    path = RAW / Path(str(s["mon_file"]).replace("\\", "/"))

    df = pd.read_csv(path)
    df["real_time"] = pd.to_datetime(df["real_time"], errors="coerce")

    zero_rows = df[pd.to_numeric(df["length"], errors="coerce").eq(0)]

    matching = intervals[
        (intervals["scenario"].astype(str) == scenario) &
        (intervals["category"].astype(str) == category)
    ]

    print(f"\n========== {scenario} | {category} ==========")

    if matching.empty:
        print("Bu senaryo için saldırı aralığı bulunamadı.")
        continue

    for idx, row in zero_rows.iterrows():
        timestamp = row["real_time"]
        print(f"\nBoş kayıt: index={idx}, zaman={timestamp}")

        matched_any = False

        for _, event in matching.iterrows():
            start = event["attack_start"]
            end = event["attack_end"]

            inside = pd.notna(timestamp) and start <= timestamp <= end

            print(
                f"  Olay: {event['event']} | "
                f"Başlangıç: {start} | Bitiş: {end} | "
                f"Saldırı aralığında: {'EVET' if inside else 'HAYIR'}"
            )

            if inside:
                matched_any = True

        results.append({
            "scenario": scenario,
            "category": category,
            "dataframe_index": int(idx),
            "real_time": timestamp,
            "inside_attack_interval": matched_any
        })

        print(
            "SONUÇ:",
            "Saldırı penceresi içinde" if matched_any
            else "Saldırı penceresi dışında"
        )

result = pd.DataFrame(results)
out = REPORTS / "zero_length_attack_interval_check.csv"
result.to_csv(out, index=False, encoding="utf-8-sig")

print("\n========== ÖZET ==========")
print(result.to_string(index=False))
print("\nRapor:", out)
print("Ham dosyalarda değişiklik yapılmadı.")
