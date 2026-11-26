from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("data/raw/zenodo_v3")

SAMPLES = {
    "Jamming": "1.10.4",
    "Jamming+Spoofing": "2.6.2",
    "Spoofing": "2.2.3,2.3.3",
}

COLUMNS = [
    "pseudorange_L1",
    "carrier_phase_L1",
    "doppler_L1",
    "snr_L1",
]

for category, scenario in SAMPLES.items():

    print("\n" + "=" * 85)
    print(f"KATEGORİ: {category} | SENARYO: {scenario}")
    print("=" * 85)

    matches = [
        p for p in (ROOT / category).rglob("rinex.csv")
        if p.parent.name == scenario
    ]

    if not matches:
        print("Dosya bulunamadı!")
        continue

    df = pd.read_csv(matches[0])

    for col in COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    print("\nİSTATİSTİKLER:")
    print(df[COLUMNS].describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99]).T)

    print("\nSNR VE PSEUDORANGE İLİŞKİSİ:")

    valid = df[["pseudorange_L1", "snr_L1"]].dropna()

    if len(valid) > 0:
        print("Geçerli satır:", len(valid))
        print("Korelasyon:", valid.corr().iloc[0, 1])

        difference = (
            valid["pseudorange_L1"] - valid["snr_L1"]
        ).abs()

        print("Mutlak fark medyanı:", difference.median())
        print("Mutlak fark minimumu:", difference.min())

    print("\nANORMAL SNR ÖRNEKLERİ:")

    abnormal = df[
        df["snr_L1"].notna()
        & (
            (df["snr_L1"] < 0)
            | (df["snr_L1"] > 100)
        )
    ]

    print("Anormal satır sayısı:", len(abnormal))

    if not abnormal.empty:
        print(
            abnormal[
                ["time", "satellite"] + COLUMNS
            ].head(8).to_string(index=False)
        )

print("\nL1 TANILAMA TAMAMLANDI.")