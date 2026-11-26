
import pandas as pd
from pathlib import Path

root = Path("data/raw/zenodo_v3")

examples = [
    ("Jamming", "Jamming/dynamic/High Power (_10W)/Bands_E1_E5_E5a_E5b_E6_L1_L2_L3_L5/1.10.4"),
    ("Combined", "Jamming+Spoofing/dynamic/Low Power (_100mW)/Bands_L1/2.6.2"),
    ("Spoofing", "Spoofing/dynamic/Medium Power (_1W)/Bands_E1_E5_L1_L2_L5/2.2.3,2.3.3"),
]

files = [
    ("mon_rf.csv", "real_time"),
    ("nav_pvt.csv", "real_time"),
    ("rinex.csv", "time"),
]

for label, folder in examples:
    directory = root / folder

    print("\n" + "#" * 75)
    print("SENARYO:", label)
    print("#" * 75)

    for filename, time_col in files:
        path = directory / filename
        df = pd.read_csv(path, low_memory=False)

        print("\n" + "-" * 60)
        print(filename)
        print("-" * 60)

        # Eksik değer analizi
        missing = df.isna().sum()
        missing = missing[missing > 0].sort_values(ascending=False)

        print("\nEksik değer bulunan sütunlar:")
        if len(missing) == 0:
            print("Eksik değer yok.")
        else:
            print(missing.to_string())

        # Zaman analizi
        times = pd.to_datetime(df[time_col], errors="coerce")
        valid_times = times.dropna().sort_values()
        unique_times = valid_times.drop_duplicates()

        print("\nGeçerli zaman sayısı:", len(valid_times))
        print("Benzersiz zaman sayısı:", len(unique_times))
        print("Geçersiz zaman sayısı:", times.isna().sum())

        if len(unique_times) > 1:
            print("Başlangıç:", unique_times.iloc[0])
            print("Bitiş:", unique_times.iloc[-1])

            differences = unique_times.diff().dt.total_seconds()
            print("\nZaman aralığı dağılımı (saniye):")
            print(differences.value_counts().head(8).to_string())

        # MON-RF tekrar analizi
        if filename == "mon_rf.csv":
            duplicated = df[df.duplicated(time_col, keep=False)]

            print("\nTekrarlı zaman damgası grupları:")
            if duplicated.empty:
                print("Tekrarlı kayıt yok.")
            else:
                for timestamp, group in duplicated.groupby(time_col):
                    print("\nZaman:", timestamp)
                    print("Kayıt sayısı:", len(group))

                    differing = [
                        col for col in group.columns
                        if group[col].nunique(dropna=False) > 1
                    ]

                    print("Farklı değer içeren sütunlar:", differing)

                    selected = [
                        col for col in [
                            "jamInd_01", "jamInd_02",
                            "jammingState_01", "jammingState_02",
                            "antPower_01", "antPower_02",
                            "noisePerMS_01", "noisePerMS_02",
                            "magI_01", "magI_02",
                            "payload"
                        ]
                        if col in group.columns
                    ]

                    print(group[selected].to_string(index=False))

        # RINEX epoch analizi
        if filename == "rinex.csv":
            epoch_counts = df.groupby(time_col)["satellite"].count()

            print("\nUydu sayısı istatistikleri:")
            print(epoch_counts.describe().round(2).to_string())

            print("\nEn az uydu gözlemi olan ilk 5 epoch:")
            print(epoch_counts.nsmallest(5).to_string())

            print("\nEn fazla uydu gözlemi olan ilk 5 epoch:")
            print(epoch_counts.nlargest(5).to_string())
