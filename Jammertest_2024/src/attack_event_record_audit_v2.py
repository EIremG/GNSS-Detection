from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "zenodo_v3"
REPORTS = ROOT / "reports"

labels = pd.read_csv(REPORTS / "jammertest_final_label_audit.csv")
intervals = pd.read_csv(REPORTS / "jammertest_final_attack_intervals.csv")

intervals["attack_start"] = pd.to_datetime(intervals["attack_start"])
intervals["attack_end"] = pd.to_datetime(intervals["attack_end"])

mon_files = list(RAW.rglob("mon_rf.csv"))
events_out = []
scenarios_out = []

for _, label in labels.iterrows():
    scenario = str(label["scenario"]).strip()
    category = str(label["category_folder"]).strip()
    cls = str(label["info_standardized_class"]).strip()

    # Tam klasör adı + kategori klasörü eşleşmesi
    matches = [
        p for p in mon_files
        if p.parent.name.strip() == scenario
        and p.relative_to(RAW).parts[0].strip() == category
    ]

    if len(matches) != 1:
        scenarios_out.append({
            "scenario": scenario,
            "class": cls,
            "status": f"EXACT_MATCH_COUNT_{len(matches)}",
            "total_records": None,
            "attack_records": None
        })
        continue

    file = matches[0]
    df = pd.read_csv(file, low_memory=False)
    df["real_time"] = pd.to_datetime(df["real_time"], errors="coerce")
    df = df.dropna(subset=["real_time"]).copy()

    ev = intervals[intervals["scenario"].astype(str).str.strip() == scenario]
    union_mask = pd.Series(False, index=df.index)

    for event_no, (_, event) in enumerate(ev.iterrows(), 1):
        start = event["attack_start"]
        end = event["attack_end"]
        mask = df["real_time"].between(start, end, inclusive="both")
        union_mask |= mask

        events_out.append({
            "scenario": scenario,
            "class": cls,
            "event_number": event_no,
            "event": event.get("event", ""),
            "attack_start": start,
            "attack_end": end,
            "records": int(mask.sum()),
            "first_record": df.loc[mask, "real_time"].min() if mask.any() else None,
            "last_record": df.loc[mask, "real_time"].max() if mask.any() else None,
            "status": "OK" if mask.any() else "NO_RECORDS"
        })

    scenarios_out.append({
        "scenario": scenario,
        "class": cls,
        "status": "OK",
        "total_records": len(df),
        "attack_records": int(union_mask.sum()),
        "event_count": len(ev),
        "mon_file": str(file.relative_to(RAW))
    })

    # 1.11.7 özel sınır kontrolü
    if scenario == "1.11.7":
        event = ev.iloc[0]
        start, end = event["attack_start"], event["attack_end"]
        selected = df[df["real_time"].between(start, end, inclusive="both")]

        print("\n===== 1.11.7 SINIR KONTROLÜ =====")
        print("Kayıt sayısı:", len(selected))
        print("Benzersiz zaman damgası:", selected["real_time"].nunique())
        print("İlk zaman:", selected["real_time"].min())
        print("Son zaman:", selected["real_time"].max())
        print("Başlangıçtan önce/sonra değil, sınırdaki kayıtlar:")
        print(df[
            df["real_time"].between(
                start - pd.Timedelta(seconds=2),
                start + pd.Timedelta(seconds=2)
            )
            | df["real_time"].between(
                end - pd.Timedelta(seconds=2),
                end + pd.Timedelta(seconds=2)
            )
        ]["real_time"].to_string(index=False))

event_df = pd.DataFrame(events_out)
scenario_df = pd.DataFrame(scenarios_out)

event_df.to_csv(REPORTS / "attack_event_record_audit_v2.csv", index=False)
scenario_df.to_csv(REPORTS / "attack_scenario_record_audit_v2.csv", index=False)

print("\n===== OLAY KAYITLARI =====")
print(event_df[
    ["scenario", "class", "event_number", "records", "status"]
].to_string(index=False))

print("\n===== SENARYO TOPLAMLARI =====")
print(scenario_df.to_string(index=False))

valid = scenario_df[scenario_df["status"] == "OK"]
print("\n===== SINIF TOPLAMLARI =====")
print(valid.groupby("class")[["total_records", "attack_records", "event_count"]].sum())

print("\nRAPORLAR:")
print(REPORTS / "attack_event_record_audit_v2.csv")
print(REPORTS / "attack_scenario_record_audit_v2.csv")
