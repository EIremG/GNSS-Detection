
import pandas as pd
from pathlib import Path

root = Path("data/raw/zenodo_v3")

examples = [
    (
        "Jamming",
        "Jamming/dynamic/High Power (_10W)/Bands_E1_E5_E5a_E5b_E6_L1_L2_L3_L5/1.10.4"
    ),
    (
        "Combined",
        "Jamming+Spoofing/dynamic/Low Power (_100mW)/Bands_L1/2.6.2"
    ),
    (
        "Spoofing",
        "Spoofing/dynamic/Medium Power (_1W)/Bands_E1_E5_L1_L2_L5/2.2.3,2.3.3"
    ),
]

for label, folder in examples:
    path = root / folder / "rinex.csv"
    df = pd.read_csv(path, low_memory=False)

    print("\n" + "#" * 70)
    print("SENARYO:", label)
    print("#" * 70)

    print("\nSÜTUN VERİ TİPLERİ:")
    print(df.dtypes.to_string())

    for col in ["snr_L1", "snr_L2"]:
        print("\n" + "-" * 50)
        print("SÜTUN:", col)
        print("-" * 50)

        values = pd.to_numeric(df[col], errors="coerce")

        print("Toplam kayıt:", len(values))
        print("Sayısal olmayan / eksik:", values.isna().sum())
        print("Negatif değer:", (values < 0).sum())
        print("0–100 aralığı dışında:", ((values < 0) | (values > 100)).sum())

        print("\nİstatistikler:")
        print(
            values.describe(
                percentiles=[0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99]
            ).to_string()
        )

        print("\nEn küçük 10 değer:")
        print(
            df.loc[values.nsmallest(10).index,
                   ["time", "satellite", col]].to_string(index=False)
        )

        print("\nEn büyük 10 değer:")
        print(
            df.loc[values.nlargest(10).index,
                   ["time", "satellite", col]].to_string(index=False)
        )

        print("\nİlk 10 ham kayıt:")
        print(df[["time", "satellite", col]].head(10).to_string(index=False))
