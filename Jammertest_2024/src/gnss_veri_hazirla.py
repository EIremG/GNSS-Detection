
import json
import zipfile
import csv
import re
from pathlib import Path
from collections import defaultdict
from statistics import mean

# --------------------------------------------------
# AYARLAR
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
ZIP_DIR = BASE_DIR.parent.parent
OUTPUT_DIR = BASE_DIR / "processed_output"
OUTPUT_DIR.mkdir(exist_ok=True)

ZIP_NUMBERS = range(21, 31)

# --------------------------------------------------
# YARDIMCI FONKSIYONLAR
# --------------------------------------------------

def numeric_values(value):
    """Ä°Ã§ iÃ§e listelerden sayÄ±sal deÄŸerleri Ã§Ä±karÄ±r."""
    result = []

    if isinstance(value, bool) or value is None:
        return result

    if isinstance(value, (int, float)):
        return [float(value)]

    if isinstance(value, list):
        for item in value:
            result.extend(numeric_values(item))

    return result


def summarize(value, prefix, row):
    """Bir Ã¶lÃ§Ã¼m alanÄ± iÃ§in temel istatistikleri hesaplar."""
    values = numeric_values(value)

    row[f"{prefix}_n"] = len(values)

    if values:
        row[f"{prefix}_mean"] = mean(values)
        row[f"{prefix}_min"] = min(values)
        row[f"{prefix}_max"] = max(values)
    else:
        row[f"{prefix}_mean"] = None
        row[f"{prefix}_min"] = None
        row[f"{prefix}_max"] = None


def load_json_from_zip(archive, filename):
    with archive.open(filename) as file:
        return json.load(file)


# --------------------------------------------------
# JSON YAPISINI KONTROL ET
# --------------------------------------------------


def process_hour(raw_data, nav_data, zip_number, hour):
    raw_times = raw_data["recordTime"]
    nav_times = nav_data["recordTime"]

    # AynÄ± zaman damgasÄ±na sahip kayÄ±tlarÄ± ayrÄ± ayrÄ± koru.
    raw_groups = defaultdict(list)
    nav_groups = defaultdict(list)

    for i, timestamp in enumerate(raw_times):
        raw_groups[str(timestamp)].append(i)

    for i, timestamp in enumerate(nav_times):
        nav_groups[str(timestamp)].append(i)

    all_times = sorted(set(raw_groups) | set(nav_groups))

    raw_fields = [
        key for key in raw_data
        if key != "recordTime"
    ]

    nav_fields = [
        key for key in nav_data
        if key != "recordTime"
    ]

    rows = []

    for timestamp in all_times:
        raw_indices = raw_groups.get(timestamp, [])
        nav_indices = nav_groups.get(timestamp, [])

        record_count = max(len(raw_indices), len(nav_indices))

        for occurrence in range(record_count):
            ri = (
                raw_indices[occurrence]
                if occurrence < len(raw_indices)
                else None
            )

            ni = (
                nav_indices[occurrence]
                if occurrence < len(nav_indices)
                else None
            )

            if ri is None:
                status = "NAVSAT_ONLY"
            elif ni is None:
                status = "RAWX_ONLY"
            elif len(raw_indices) == 1 and len(nav_indices) == 1:
                status = "UNIQUE_MATCH"
            else:
                status = "DUPLICATE_OCCURRENCE_MATCH"

            row = {
                "timestamp": timestamp,
                "zip_no": zip_number,
                "hour_file": hour,
                "occurrence": occurrence + 1,
                "raw_record_index": ri,
                "nav_record_index": ni,
                "match_status": status,
            }

            for field in raw_fields:
                if ri is not None:
                    summarize(
                        raw_data[field][ri],
                        f"RAWX_{field}",
                        row
                    )
                else:
                    row[f"RAWX_{field}_n"] = 0
                    row[f"RAWX_{field}_mean"] = None
                    row[f"RAWX_{field}_min"] = None
                    row[f"RAWX_{field}_max"] = None

            for field in nav_fields:
                if ni is not None:
                    summarize(
                        nav_data[field][ni],
                        f"NAVSAT_{field}",
                        row
                    )
                else:
                    row[f"NAVSAT_{field}_n"] = 0
                    row[f"NAVSAT_{field}_mean"] = None
                    row[f"NAVSAT_{field}_min"] = None
                    row[f"NAVSAT_{field}_max"] = None

            rows.append(row)

    return rows


# --------------------------------------------------
# ANA ISLEM
# --------------------------------------------------

def main():
    all_rows = []
    report = []

    for zip_number in ZIP_NUMBERS:
        zip_path = ZIP_DIR / f"{zip_number}.zip"

        if not zip_path.exists():
            print(f"ZIP bulunamadi: {zip_path}")
            continue

        print(f"\nZIP {zip_number} aciliyor...")

        with zipfile.ZipFile(zip_path, "r") as archive:

            names = set(archive.namelist())

            observation_files = [
                name for name in names
                if re.fullmatch(r"observation\d+\.json", Path(name).name)
            ]

            hours = sorted(
                int(re.search(r"(\d+)", Path(name).stem).group(1))
                for name in observation_files
            )

            for hour in hours:
                raw_name = f"observation{hour}.json"
                nav_name = f"satelliteInfomation{hour}.json"

                if raw_name not in names or nav_name not in names:
                    print(f"Eksik dosya: {raw_name} veya {nav_name}")
                    report.append({
                        "zip_no": zip_number,
                        "hour": hour,
                        "status": "DOSYA_EKSIK"
                    })
                    continue

                print(f"  Saat {hour}: JSON okunuyor...")

                raw_data = load_json_from_zip(archive, raw_name)
                nav_data = load_json_from_zip(archive, nav_name)

                rows = process_hour(
                    raw_data,
                    nav_data,
                    zip_number,
                    hour
                )

                all_rows.extend(rows)

                report.append({
                    "zip_no": zip_number,
                    "hour": hour,
                    "status": "OK",
                    "records": len(rows),
                    "first_time": rows[0]["timestamp"],
                    "last_time": rows[-1]["timestamp"]
                })

                del raw_data, nav_data, rows

                print(f"  Saat {hour}: tamamlandi.")

    if not all_rows:
        raise RuntimeError("Hic veri islenemedi.")

    output_file = OUTPUT_DIR / "gnss_ozellikler.csv"

    print("\nCSV yaziliyor...")

    fieldnames = list(dict.fromkeys(
        key for row in all_rows for key in row
    ))

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
            extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(all_rows)

    report_file = OUTPUT_DIR / "islem_raporu.csv"

    with report_file.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(report[0].keys())
        )
        writer.writeheader()
        writer.writerows(report)

    print("\nISLEM TAMAMLANDI!")
    print(f"Toplam kayit: {len(all_rows)}")
    print(f"CSV: {output_file}")
    print(f"Rapor: {report_file}")


if __name__ == "__main__":
    main()

