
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

    print("\n" + "#" * 65)
    print("SENARYO:", label)
    print("#" * 65)

    # MON-RF
    rf = pd.read_csv(directory / "mon_rf.csv", low_memory=False)
    rf["real_time"] = pd.to_datetime(rf["real_time"])

    print("\nMON-RF:")
    missing_rows = rf[rf.isna().any(axis=1)]
    print("Eksik veri içeren satır sayısı:", len(missing_rows))

    if len(missing_rows):
        print(missing_rows[["real_time"]].to_string(index=False))

    duplicated = rf[rf.duplicated("real_time", keep=False)]
    print("Tekrarlı zaman damgalı kayıt sayısı:", len(duplicated))

    if len(duplicated):
        print(duplicated[["real_time", "jamInd_01", "jamInd_02",
                          "magI_01", "magI_02"]].to_string(index=False))

    # NAV-PVT
    nav = pd.read_csv(directory / "nav_pvt.csv", low_memory=False)
    nav["real_time"] = pd.to_datetime(nav["real_time"])
    nav = nav.sort_values("real_time")

    print("\nNAV-PVT:")
    diffs = nav["real_time"].diff().dt.total_seconds()
    print("Zaman aralığı dağılımı:")
    print(diffs.value_counts().sort_index().to_string())

    useful = [
        "fixType", "gSpeed", "hAcc", "hMSL", "headAcc",
        "headMot", "height", "lat", "lon", "numSV",
        "pDOP", "sAcc", "tAcc", "vAcc", "velD", "velE", "velN"
    ]

    print("Kullanılabilir özelliklerin eksik değerleri:")
    print(nav[useful].isna().sum().to_string())

    # RINEX
    rinex = pd.read_csv(directory / "rinex.csv", low_memory=False)
    rinex["time"] = pd.to_datetime(rinex["time"])

    rinex["second"] = rinex["time"].dt.floor("s")

    print("\nRINEX:")
    print("Toplam uydu gözlemi:", len(rinex))
    print("Benzersiz epoch:", rinex["time"].nunique())

    per_second = rinex.groupby("second").agg(
        observation_count=("satellite", "count"),
        satellite_count=("satellite", "nunique"),
        snr_L1_mean=("snr_L1", "mean"),
        snr_L2_mean=("snr_L2", "mean")
    )

    print("Saniye başına gözlem istatistikleri:")
    print(per_second.describe().round(2).to_string())

    print("Örnek saniyelik kayıtlar:")
    print(per_second.head(5).round(2).to_string())
