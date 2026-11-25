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

for col in ["rawx_timestamp", "nav_timestamp"]:
    print(f"\n--- {col} ---")
    print("Eksik değer:", df[col].isna().sum())
    print("Benzersiz değer:", df[col].nunique())
    print("İlk 12 kayıt:")
    print(df[col].head(12).to_string(index=False))

print("\n--- OLAY GRUPLARINDA ZAMAN DAMGASI ORNEKLERI ---")

for group in df["event_group"].drop_duplicates():
    part = df[df["event_group"] == group]

    print(f"\n{group} | kayıt sayısı: {len(part)}")
    print("RAWX:", part["rawx_timestamp"].iloc[0],
          "->", part["rawx_timestamp"].iloc[-1])
    print("NAV: ", part["nav_timestamp"].iloc[0],
          "->", part["nav_timestamp"].iloc[-1])
