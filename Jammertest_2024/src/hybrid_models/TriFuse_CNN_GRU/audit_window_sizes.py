from pathlib import Path
import os
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = Path(
    os.environ.get(
        "GNSS_DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "GNSS_ANA_DENEY_4FOLD.csv"
    )
)
df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')

df["rawx_timestamp"] = pd.to_datetime(df["rawx_timestamp"])
df["cv_fold"] = df["cv_fold"].astype(int)

window_sizes = [5, 10, 20, 30]

print("\n--- PENCERE BOYUTU ANALIZI ---")

for window_size in window_sizes:

    stride = window_size // 2
    total_windows = 0

    print(f"\nPencere: {window_size} saniye")
    print(f"Adim araligi: {stride} saniye")

    group_results = []

    for group_name, group in df.groupby("event_group"):

        group = group.sort_values("rawx_timestamp")

        record_count = len(group)

        if record_count < window_size:
            window_count = 0
        else:
            window_count = (
                1 + (record_count - window_size) // stride
            )

        total_windows += window_count

        group_results.append({
            "event_group": group_name,
            "class": group["final_class"].iloc[0],
            "fold": group["cv_fold"].iloc[0],
            "records": record_count,
            "windows": window_count
        })

    result = pd.DataFrame(group_results)

    print("Toplam pencere:", total_windows)

    print("\nFold ve sinif bazinda:")
    print(
        result.groupby(
            ["fold", "class"]
        )["windows"].sum().to_string()
    )

    print("\nOlay grubu bazinda en az pencere:")
    print(result["windows"].min())

    print("Sifir pencereli olay sayisi:",
          (result["windows"] == 0).sum())
