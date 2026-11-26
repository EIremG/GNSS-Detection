import csv
import math
import statistics
from pathlib import Path
from datetime import datetime
from bisect import bisect_left
from collections import defaultdict

ROOT = Path("data/raw/zenodo_v3")
MODEL_READY = Path("data/processed/model_ready/group_A_18_features.csv")
REPORTS = Path("reports")

CANDIDATES = [
    "fixType", "gSpeed", "hAcc", "hMSL",
    "headAcc", "headMot", "height", "numSV",
    "pDOP", "sAcc", "tAcc", "vAcc",
    "velD", "velE", "velN", "lat", "lon"
]

def parse_time(value):
    if not value:
        return None
    value = value.strip()
    if not value or value.lower() in ("nan", "none", "null"):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None

def numeric(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def read_csv_summary(path, candidate_fields=None):
    count = 0
    times = []
    fieldnames = []
    feature_values = defaultdict(list)

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []

        for row in reader:
            count += 1

            t = parse_time(row.get("real_time", ""))
            if t is not None:
                times.append(t)

            if candidate_fields:
                for field in candidate_fields:
                    if field in row:
                        value = numeric(row.get(field))
                        if value is not None:
                            feature_values[field].append(value)

    return count, fieldnames, times, feature_values

def nearest_distances(reference_times, query_times):
    ref = sorted(set(reference_times))
    if not ref:
        return []

    result = []
    for t in query_times:
        pos = bisect_left(ref, t)
        options = []
        if pos < len(ref):
            options.append(abs((ref[pos] - t).total_seconds()))
        if pos > 0:
            options.append(abs((ref[pos - 1] - t).total_seconds()))
        if options:
            result.append(min(options))
    return result

def time_stats(times):
    unique = sorted(set(times))
    intervals = [
        (unique[i] - unique[i - 1]).total_seconds()
        for i in range(1, len(unique))
    ]
    positive = [x for x in intervals if x > 0]

    return {
        "valid_times": len(times),
        "unique_times": len(unique),
        "duplicate_times": len(times) - len(unique),
        "median_interval_sec": statistics.median(positive) if positive else None,
        "gaps_over_1_5_sec": sum(x > 1.5 for x in positive),
        "unique_times_sorted": unique
    }

print("=" * 70)
print("MON - NAV-PVT SON ON KONTROLU")
print("=" * 70)

if not ROOT.exists():
    raise FileNotFoundError(f"Raw veri klasörü bulunamadı: {ROOT}")

if not MODEL_READY.exists():
    raise FileNotFoundError(f"Model-ready dosyası bulunamadı: {MODEL_READY}")

mon_files = {
    p.parent.resolve(): p
    for p in ROOT.rglob("mon_rf.csv")
}
nav_files = {
    p.parent.resolve(): p
    for p in ROOT.rglob("nav_pvt.csv")
}

print(f"\nMON dosyası bulunan klasör: {len(mon_files)}")
print(f"NAV-PVT dosyası bulunan klasör: {len(nav_files)}")

# Model-ready MON zamanlarını senaryoya göre oku.
model_times = defaultdict(list)
model_counts = defaultdict(int)

with MODEL_READY.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    required = {"scenario", "real_time"}
    missing = required - set(reader.fieldnames or [])
    if missing:
        raise ValueError(f"Model-ready dosyasında eksik sütunlar: {sorted(missing)}")

    for row in reader:
        scenario = (row.get("scenario") or "").strip()
        t = parse_time(row.get("real_time", ""))
        model_counts[scenario] += 1
        if t is not None:
            model_times[scenario].append(t)

scenario_rows = []
feature_rows = []
matched_scenarios = 0

for folder in sorted(set(mon_files) | set(nav_files), key=str):
    mon_path = mon_files.get(folder)
    nav_path = nav_files.get(folder)

    scenario = folder.name
    category = folder.parent.name

    if not mon_path or not nav_path:
        scenario_rows.append({
            "category": category,
            "scenario": scenario,
            "status": "MON_OR_NAV_MISSING"
        })
        continue

    matched_scenarios += 1

    mon_count, mon_fields, mon_times, _ = read_csv_summary(mon_path)
    nav_count, nav_fields, nav_times, nav_values = read_csv_summary(
        nav_path, CANDIDATES
    )

    mon_stats = time_stats(mon_times)
    nav_stats = time_stats(nav_times)

    # Model-ready dosyasındaki senaryo adı klasör adıyla eşleştirilir.
    mr_times = model_times.get(scenario, [])
    mr_count = model_counts.get(scenario, 0)

    distances = nearest_distances(nav_times, mr_times)

    def coverage(threshold):
        if not distances:
            return 0.0
        return 100.0 * sum(d <= threshold for d in distances) / len(distances)

    scenario_rows.append({
        "category": category,
        "scenario": scenario,
        "status": "MATCHED",
        "mon_records": mon_count,
        "nav_records": nav_count,
        "mon_valid_times": mon_stats["valid_times"],
        "nav_valid_times": nav_stats["valid_times"],
        "mon_duplicate_times": mon_stats["duplicate_times"],
        "nav_duplicate_times": nav_stats["duplicate_times"],
        "mon_median_interval_sec": mon_stats["median_interval_sec"],
        "nav_median_interval_sec": nav_stats["median_interval_sec"],
        "nav_gaps_over_1_5_sec": nav_stats["gaps_over_1_5_sec"],
        "model_ready_records": mr_count,
        "model_ready_valid_times": len(mr_times),
        "matched_time_records": len(distances),
        "coverage_0_25_sec_pct": coverage(0.25),
        "coverage_0_50_sec_pct": coverage(0.50),
        "coverage_1_00_sec_pct": coverage(1.00),
        "nav_has_prRes": any("prres" in c.lower() for c in nav_fields)
    })

    for field in CANDIDATES:
        vals = nav_values.get(field, [])
        unique_vals = set(vals)

        feature_rows.append({
            "category": category,
            "scenario": scenario,
            "feature": field,
            "column_exists": field in nav_fields,
            "valid_count": len(vals),
            "missing_or_invalid_count": nav_count - len(vals),
            "unique_value_count": len(unique_vals),
            "minimum": min(vals) if vals else None,
            "maximum": max(vals) if vals else None,
            "is_constant": len(unique_vals) <= 1
        })

    print(
        f"{scenario}: MON={mon_count}, NAV={nav_count}, "
        f"model-ready={mr_count}, "
        f"NAV örtüşme (0.5 sn)=%{coverage(0.50):.2f}"
    )

REPORTS.mkdir(parents=True, exist_ok=True)

scenario_file = REPORTS / "nav_pvt_preflight_scenario.csv"
feature_file = REPORTS / "nav_pvt_preflight_features.csv"

def write_report(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row.keys()))
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

write_report(scenario_file, scenario_rows)
write_report(feature_file, feature_rows)

print("\n" + "=" * 70)
print("GENEL SONUÇ")
print("=" * 70)
print(f"MON ve NAV-PVT birlikte bulunan senaryo: {matched_scenarios}")
print(f"Model-ready senaryo sayısı: {len(model_counts)}")
print(f"Senaryo raporu: {scenario_file}")
print(f"Özellik raporu: {feature_file}")

if matched_scenarios != 18:
    print("\nUYARI: 18 senaryonun tamamı eşleşmedi. Dosya eşleştirmesini incelemeliyiz.")
else:
    print("\n18 senaryonun tamamında MON ve NAV-PVT dosyası bulundu.")

print("\nKontrol tamamlandı. Ham veriler değiştirilmedi.")
