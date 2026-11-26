
from pathlib import Path
import json
import pandas as pd

ROOT = Path("data/raw/zenodo_v3")
COMMON = pd.read_csv("reports/jammertest_common_time.csv")

for _, row in COMMON.iterrows():

    folder_name = row["folder"]
    category = row["category"]

    folders = list((ROOT / category).rglob("scenario.json"))
    scenario_file = next(
        (p for p in folders if p.parent.name == folder_name),
        None
    )

    if scenario_file is None:
        continue

    data = json.loads(
        scenario_file.read_text(encoding="utf-8-sig")
    )

    common_start = pd.to_datetime(row["common_start"])
    common_end = pd.to_datetime(row["common_end"])

    print("\n" + "=" * 75)
    print("SENARYO:", folder_name)
    print("ORTAK ARALIK:", common_start, "-", common_end)

    for event in data.get("attack_log", []):

        timestamp = event.get("timestamp_utc")
        description = event.get("event", "")

        if not timestamp:
            continue

        utc_time = pd.to_datetime(timestamp, utc=True)

        # İki saatlik olası yerel zaman dönüşümü
        local_candidate = (
            utc_time.tz_convert(None)
            - pd.Timedelta(hours=2)
        )

        inside = common_start <= local_candidate <= common_end

        print("\nUTC:", utc_time)
        print("CSV ile olası eşleşme:", local_candidate)
        print("Ortak aralıkta mı?:", inside)
        print("Olay:", description)

print("\nSALDIRI ZAMANI DENETİMİ TAMAMLANDI.")
