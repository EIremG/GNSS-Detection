
import pandas as pd
from pathlib import Path

root = Path("data/raw/zenodo_v3")

examples = [
    ("Jamming", "Jamming/dynamic/High Power (_10W)/Bands_E1_E5_E5a_E5b_E6_L1_L2_L3_L5/1.10.4"),
    ("Combined", "Jamming+Spoofing/dynamic/Low Power (_100mW)/Bands_L1/2.6.2"),
    ("Spoofing", "Spoofing/dynamic/Medium Power (_1W)/Bands_E1_E5_L1_L2_L5/2.2.3,2.3.3"),
]

for label, folder in examples:
    directory = root / folder

    print("\n" + "=" * 65)
    print(label, "-", folder)
    print("=" * 65)

    for filename, time_col in [
        ("mon_rf.csv", "real_time"),
        ("nav_pvt.csv", "real_time"),
        ("rinex.csv", "time"),
    ]:
        path = directory / filename

        df = pd.read_csv(path, low_memory=False)

        print(f"\n--- {filename} ---")
        print("Satır sayısı:", len(df))
        print("Sütun sayısı:", len(df.columns))
        print(
            "Tekrarlanan zaman sayısı:",
            df.duplicated(subset=[time_col]).sum()
        )
        print("Eksik değer sayısı:", int(df.isna().sum().sum()))

        if filename == "mon_rf.csv":
            print("Zaman başına kayıt dağılımı:")
            print(df.groupby(time_col).size().value_counts().head(10))

        if filename == "rinex.csv":
            print("Zaman başına uydu sayısı:")
            print(df.groupby(time_col)["satellite"].count().describe())

        print("Sütunlar:", list(df.columns))
