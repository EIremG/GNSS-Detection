
from pathlib import Path
import pandas as pd

REPORT = Path("reports/jammertest_scenario_inventory.csv")
OUTPUT = Path("reports")
OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(REPORT)

streams = ["mon_rf", "nav_pvt", "rinex"]
results = []

for _, row in df.iterrows():

    starts = [
        pd.to_datetime(row[f"{stream}_start"], errors="coerce")
        for stream in streams
    ]

    ends = [
        pd.to_datetime(row[f"{stream}_end"], errors="coerce")
        for stream in streams
    ]

    if any(pd.isna(value) for value in starts + ends):
        print("Eksik zaman:", row["folder"])
        continue

    common_start = max(starts)
    common_end = min(ends)

    valid = common_start <= common_end

    duration = (
        (common_end - common_start).total_seconds()
        if valid else 0
    )

    result = {
        "category": row["category"],
        "folder": row["folder"],
        "common_start": common_start,
        "common_end": common_end,
        "common_duration_seconds": duration,
        "valid_common_interval": valid,
        "mon_rf_rows": row["mon_rf_rows"],
        "nav_pvt_rows": row["nav_pvt_rows"],
        "rinex_rows": row["rinex_rows"]
    }

    results.append(result)

    print("\nSenaryo:", row["folder"])
    print("Ortak başlangıç:", common_start)
    print("Ortak bitiş:", common_end)
    print("Ortak süre (dakika):", round(duration / 60, 2))
    print("Geçerli:", valid)

output = pd.DataFrame(results)

output.to_csv(
    OUTPUT / "jammertest_common_time.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 65)
print("ORTAK ZAMAN DENETİMİ TAMAMLANDI")
print("Geçerli:", output["valid_common_interval"].sum())
print("Geçersiz:", (~output["valid_common_interval"]).sum())
print("Rapor: reports/jammertest_common_time.csv")
print("=" * 65)
