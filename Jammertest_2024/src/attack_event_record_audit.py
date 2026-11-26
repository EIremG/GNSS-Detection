from pathlib import Path
import pandas as pd
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "zenodo_v3"
REPORTS = ROOT / "reports"

interval_file = REPORTS / "jammertest_final_attack_intervals.csv"
label_file = REPORTS / "jammertest_final_label_audit.csv"

def norm(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())

def classify(value):
    s = str(value).upper()
    if "JAMMING+SPOOFING" in s:
        return "Jamming+Spoofing"
    if "SPOOFING" in s:
        return "Spoofing"
    if "JAMMING" in s:
        return "Jamming"
    return "Unknown"

intervals = pd.read_csv(interval_file)
labels = pd.read_csv(label_file)

required = ["scenario", "attack_start", "attack_end"]
missing = [c for c in required if c not in intervals.columns]
if missing:
    raise ValueError(f"Aralık dosyasında eksik sütunlar: {missing}")

intervals["attack_start"] = pd.to_datetime(intervals["attack_start"], errors="coerce")
intervals["attack_end"] = pd.to_datetime(intervals["attack_end"], errors="coerce")

labels["class"] = labels["info_standardized_class"].apply(classify)

mon_files = list(RAW.rglob("mon_rf.csv"))
event_results = []
scenario_results = []

for _, label in labels.iterrows():
    scenario = str(label["scenario"])
    cls = label["class"]

    matched_files = [
        p for p in mon_files
        if norm(scenario) in norm(str(p.relative_to(RAW)))
    ]

    if len(matched_files) != 1:
        scenario_results.append({
            "scenario": scenario,
            "class": cls,
            "status": f"MON file match count: {len(matched_files)}",
            "total_records": None,
            "records_in_attack_union": None,
            "event_count": None
        })
        continue

    file = matched_files[0]
    df = pd.read_csv(file, low_memory=False)

    if "real_time" not in df.columns:
        continue

    df["real_time"] = pd.to_datetime(df["real_time"], errors="coerce")
    df = df.dropna(subset=["real_time"]).copy()

    scenario_intervals = intervals[
        intervals["scenario"].astype(str).map(norm) == norm(scenario)
    ].copy()

    union_mask = pd.Series(False, index=df.index)

    for event_number, (_, event) in enumerate(scenario_intervals.iterrows(), start=1):
        start = event["attack_start"]
        end = event["attack_end"]

        if pd.isna(start) or pd.isna(end) or end < start:
            count = 0
            status = "INVALID_INTERVAL"
        else:
            mask = df["real_time"].between(start, end, inclusive="both")
            count = int(mask.sum())
            union_mask |= mask
            status = "OK" if count > 0 else "NO_RECORDS_IN_WINDOW"

        event_results.append({
            "scenario": scenario,
            "class": cls,
            "event_number": event_number,
            "event": event.get("event", ""),
            "end_event": event.get("end_event", ""),
            "attack_start": start,
            "attack_end": end,
            "event_duration_seconds": (
                (end - start).total_seconds()
                if pd.notna(start) and pd.notna(end) else None
            ),
            "records_in_event": count,
            "status": status,
            "mon_file": str(file.relative_to(RAW))
        })

    scenario_results.append({
        "scenario": scenario,
        "class": cls,
        "status": "OK",
        "total_records": len(df),
        "records_in_attack_union": int(union_mask.sum()),
        "event_count": len(scenario_intervals),
        "mon_file": str(file.relative_to(RAW))
    })

event_df = pd.DataFrame(event_results)
scenario_df = pd.DataFrame(scenario_results)

event_df.to_csv(REPORTS / "attack_event_record_audit.csv", index=False)
scenario_df.to_csv(REPORTS / "attack_scenario_record_audit.csv", index=False)

print("\n===== OLAY BAZINDA KAYIT SAYILARI =====")
if not event_df.empty:
    print(event_df[
        ["scenario", "class", "event_number", "event",
         "records_in_event", "status"]
    ].to_string(index=False))

print("\n===== SENARYO BAZINDA TOPLAM =====")
print(scenario_df.to_string(index=False))

print("\n===== SINIF BAZINDA SALDIRI PENCERESİ KAYITLARI =====")
valid = scenario_df[scenario_df["status"] == "OK"]
print(valid.groupby("class")[
    ["total_records", "records_in_attack_union", "event_count"]
].sum().to_string())

print("\nRAPORLAR:")
print(REPORTS / "attack_event_record_audit.csv")
print(REPORTS / "attack_scenario_record_audit.csv")
print("\nANALİZ TAMAMLANDI.")
