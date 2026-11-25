import os
from pathlib import Path
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = Path(
    os.environ.get(
        "GNSS_DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "GNSS_ANA_DENEY_4FOLD.csv"
    )
)

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")
df["rawx_timestamp"] = pd.to_datetime(df["rawx_timestamp"])

results = []

for group, part in df.groupby("event_group", sort=False):
    part = part.sort_values("rawx_timestamp").copy()
    gaps = part["rawx_timestamp"].diff().dt.total_seconds().dropna()

    results.append({
        "event_group": group,
        "records": len(part),
        "median_gap_sec": gaps.median(),
        "min_gap_sec": gaps.min(),
        "max_gap_sec": gaps.max(),
        "gaps_over_1sec": (gaps > 1).sum(),
        "duplicate_timestamps": part["rawx_timestamp"].duplicated().sum()
    })

result = pd.DataFrame(results)

print("\n--- OLAY GRUBU ZAMAN ARALIGI DENETIMI ---")
print(result.to_string(index=False))

print("\n--- GENEL OZET ---")
print(result[[
    "median_gap_sec",
    "max_gap_sec",
    "gaps_over_1sec",
    "duplicate_timestamps"
]].describe().to_string())
