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

df = pd.read_csv(DATA_PATH, dtype=str, encoding="utf-8-sig")

features = [
    "span2_median",
    "span2_q3",
    "span1_q3",
    "span1_median",
    "rawx_cno_mean",
    "rawx_cno_std",
    "rawx_cno_max",
    "nav_cno_std",
    "nav_gps_used",
    "span2_mean"
]

for col in features:
    df[col] = pd.to_numeric(
        df[col].str.replace(",", ".", regex=False),
        errors="coerce"
    )

df["rawx_timestamp"] = pd.to_datetime(df["rawx_timestamp"])

# Her olay grubu icin tek satirlik ozet
group_summary = df.groupby(
    ["event_group", "final_class"], sort=False
).agg(
    records=("event_group", "size"),
    start_time=("rawx_timestamp", "min"),
    end_time=("rawx_timestamp", "max"),
    **{f"{col}_mean": (col, "mean") for col in features}
).reset_index()

print("\n--- OLAY GRUBU OZETLERI ---")
print(group_summary.to_string(index=False))

# Olay gruplarini esit agirlikta karsilastir
mean_columns = [f"{col}_mean" for col in features]

class_summary = group_summary.groupby("final_class")[mean_columns].median()

print("\n--- SINIFLARIN OLAY BAZLI MEDYANLARI ---")
print(class_summary.to_string())

# SPOOFING_16 grubunu diger spoofing olaylariyla karsilastir
spoof = group_summary[
    group_summary["final_class"] == "SPOOFING"
]

s16 = spoof[spoof["event_group"] == "SPOOFING_16"]
other_spoof = spoof[spoof["event_group"] != "SPOOFING_16"]

print("\n--- SPOOFING_16 VE DIGER SPOOFING OLAYLARI ---")

comparison = pd.DataFrame({
    "SPOOFING_16": s16[mean_columns].iloc[0],
    "Diger_SPOOFING_medyan": other_spoof[mean_columns].median()
})

print(comparison.to_string())
