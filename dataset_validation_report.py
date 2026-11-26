
from pathlib import Path
import json
import pandas as pd

ROOT = Path("data/raw/zenodo_v3")
OUTPUT = Path("reports")
OUTPUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "mon_rf.csv": "real_time",
    "nav_pvt.csv": "real_time",
    "rinex.csv": "time"
}

results = []

def inspect_csv(folder, filename, time_column):
    matches = list(folder.rglob(filename))

    if not matches:
        return {
            "rows": None,
            "start": None,
            "end": None,
            "missing_time": None,
            "status": "FILE NOT FOUND"
        }

    path = matches[0]

    total_rows = 0
    missing_time = 0
    min_time = None
    max_time = None

    try:
        for chunk in pd.read_csv(
            path,
            usecols=[time_column],
            chunksize=200_000,
            on_bad_lines="warn"
        ):
            total_rows += len(chunk)

            times = pd.to_datetime(
                chunk[time_column],
                errors="coerce"
            )

            missing_time += times.isna().sum()

            valid = times.dropna()

            if not valid.empty:
                chunk_min = valid.min()
                chunk_max = valid.max()

                if min_time is None or chunk_min < min_time:
                    min_time = chunk_min

                if max_time is None or chunk_max > max_time:
                    max_time = chunk_max

        return {
            "rows": total_rows,
            "start": str(min_time) if min_time is not None else None,
            "end": str(max_time) if max_time is not None else None,
            "missing_time": int(missing_time),
            "status": "OK"
        }

    except Exception as error:
        return {
            "rows": total_rows,
            "start": None,
            "end": None,
            "missing_time": missing_time,
            "status": str(error)
        }


for category in ["Jamming", "Jamming+Spoofing", "Spoofing"]:

    category_path = ROOT / category

    for scenario_file in sorted(category_path.rglob("scenario.json")):

        folder = scenario_file.parent

        with open(scenario_file, encoding="utf-8-sig") as file:
            metadata = json.load(file)

        print("\nİnceleniyor:", folder.name)

        row = {
            "category": category,
            "folder": folder.name,
            "scenario_id": metadata.get("scenario_id"),
            "attack_type": metadata.get("attack_type"),
            "description": metadata.get(
                "attack_parameters", {}
            ).get("description", "")
        }

        for filename, time_column in FILES.items():

            info = inspect_csv(
                folder,
                filename,
                time_column
            )

            prefix = filename.replace(".csv", "")

            for key, value in info.items():
                row[f"{prefix}_{key}"] = value

            print(
                filename,
                "| Kayıt:", info["rows"],
                "| Başlangıç:", info["start"],
                "| Bitiş:", info["end"],
                "| Durum:", info["status"]
            )

        results.append(row)


report = pd.DataFrame(results)

report_path = OUTPUT / "jammertest_scenario_inventory.csv"

report.to_csv(
    report_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 70)
print("DENETİM TAMAMLANDI")
print("Senaryo sayısı:", len(report))
print("Rapor:", report_path)
print("=" * 70)
