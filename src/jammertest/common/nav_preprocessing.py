from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("data/raw/zenodo_v3")
MODEL = Path("data/processed/model_ready/group_B_14_features.csv")
OUT = Path("reports")

OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MODEL)

NAV_FEATURES = [
    "fixType", "gSpeed", "hAcc", "hMSL",
    "headAcc", "headMot", "height", "numSV",
    "pDOP", "sAcc", "tAcc", "vAcc",
    "velD", "velE", "velN"
]

summary = []
feature_stats = []
fix_distributions = []
numsv_distributions = []
duplicate_records = []

for scenario, part in df.groupby("scenario", sort=True):

    mon_path = ROOT / Path(str(part["source_file"].iloc[0]))
    nav_path = mon_path.with_name("nav_pvt.csv")

    if not nav_path.exists():
        summary.append({
            "scenario": scenario,
            "status": "NAV_FILE_MISSING"
        })
        continue

    nav = pd.read_csv(nav_path)

    required = {"iTOW", "real_time", *NAV_FEATURES}
    missing_columns = required - set(nav.columns)

    if missing_columns:
        summary.append({
            "scenario": scenario,
            "status": "MISSING_COLUMNS: " + ",".join(sorted(missing_columns))
        })
        continue

    keys = pd.to_numeric(nav["iTOW"], errors="coerce")
    valid_keys = keys.notna()
    duplicate_mask = valid_keys & keys.duplicated(keep=False)

    summary.append({
        "scenario": scenario,
        "status": "OK",
        "nav_records": len(nav),
        "valid_iTOW": int(valid_keys.sum()),
        "missing_iTOW": int((~valid_keys).sum()),
        "duplicate_iTOW_rows": int(duplicate_mask.sum()),
        "duplicate_iTOW_values": int(keys[duplicate_mask].nunique()),
        "fixType_missing": int(nav["fixType"].isna().sum()),
        "numSV_missing": int(nav["numSV"].isna().sum()),
        "fixType_zero": int((nav["fixType"] == 0).sum()),
        "numSV_zero": int((nav["numSV"] == 0).sum()),
    })

    for column in ["fixType", "numSV"]:
        counts = nav[column].value_counts(dropna=False)

        for value, count in counts.items():
            record = {
                "scenario": scenario,
                "value": str(value),
                "count": int(count)
            }

            if column == "fixType":
                fix_distributions.append(record)
            else:
                numsv_distributions.append(record)

    for column in NAV_FEATURES:
        values = pd.to_numeric(nav[column], errors="coerce")
        finite = values[np.isfinite(values)]

        feature_stats.append({
            "scenario": scenario,
            "feature": column,
            "records": len(nav),
            "missing": int(values.isna().sum()),
            "finite": len(finite),
            "min": finite.min() if len(finite) else np.nan,
            "median": finite.median() if len(finite) else np.nan,
            "p99": finite.quantile(0.99) if len(finite) else np.nan,
            "max": finite.max() if len(finite) else np.nan,
            "ubx_sentinel_4294967": int(
                np.isclose(finite, 4294967.295, atol=0.000001).sum()
            ),
            "absolute_over_1m": int((finite.abs() > 1_000_000).sum())
        })

    if duplicate_mask.any():
        dup = nav.loc[duplicate_mask].copy()
        dup.insert(0, "scenario", scenario)
        duplicate_records.append(dup)

summary_df = pd.DataFrame(summary)
stats_df = pd.DataFrame(feature_stats)
fix_df = pd.DataFrame(fix_distributions)
numsv_df = pd.DataFrame(numsv_distributions)

summary_df.to_csv(
    OUT / "nav_pvt_quality_summary.csv",
    index=False, encoding="utf-8-sig"
)
stats_df.to_csv(
    OUT / "nav_pvt_feature_statistics.csv",
    index=False, encoding="utf-8-sig"
)
fix_df.to_csv(
    OUT / "nav_pvt_fixType_distribution.csv",
    index=False, encoding="utf-8-sig"
)
numsv_df.to_csv(
    OUT / "nav_pvt_numSV_distribution.csv",
    index=False, encoding="utf-8-sig"
)

if duplicate_records:
    pd.concat(duplicate_records, ignore_index=True).to_csv(
        OUT / "nav_pvt_duplicate_iTOW_records.csv",
        index=False, encoding="utf-8-sig"
    )

print("\nNAV-PVT KALITE DENETIMI")
print(summary_df.to_string(index=False))

print("\nOLASI SENTINEL / ASIRI DEGERLER")
if len(stats_df):
    flagged = stats_df[
        (stats_df["ubx_sentinel_4294967"] > 0) |
        (stats_df["absolute_over_1m"] > 0)
    ]
    print(flagged.to_string(index=False))
else:
    print("Istatistik olusturulamadi.")

print("\nRAPORLAR:")
for name in [
    "nav_pvt_quality_summary.csv",
    "nav_pvt_feature_statistics.csv",
    "nav_pvt_fixType_distribution.csv",
    "nav_pvt_numSV_distribution.csv",
    "nav_pvt_duplicate_iTOW_records.csv"
]:
    path = OUT / name
    if path.exists():
        print(path)
