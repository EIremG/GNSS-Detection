
from pathlib import Path
import pandas as pd

ROOT = Path("data/raw/zenodo_v3")

# Sadece çalışacağımız üç saldırı kategorisi
CATEGORIES = ["Jamming", "Jamming+Spoofing", "Spoofing"]

for category in CATEGORIES:
    print("\n" + "=" * 90)
    print(f"KATEGORİ: {category}")
    print("=" * 90)

    files = sorted((ROOT / category).rglob("rinex.csv"))

    for path in files:
        print("\n" + "-" * 80)
        print(f"Senaryo: {path.parent.name}")
        print(f"Dosya: {path}")

        try:
            df = pd.read_csv(path, low_memory=False)

            df["snr_L1"] = pd.to_numeric(
                df["snr_L1"], errors="coerce"
            )

            abnormal = df[
                df["snr_L1"].notna()
                & (
                    (df["snr_L1"] < 0)
                    | (df["snr_L1"] > 100)
                )
            ]

            print(f"Toplam satır: {len(df)}")
            print(f"Anormal L1 SNR satırı: {len(abnormal)}")

            columns = [
                "time",
                "satellite",
                "pseudorange_L1",
                "carrier_phase_L1",
                "doppler_L1",
                "snr_L1",
                "pseudorange_L2",
                "carrier_phase_L2",
                "doppler_L2",
                "snr_L2",
            ]

            columns = [c for c in columns if c in df.columns]

            if abnormal.empty:
                print("Anormal L1 SNR değeri bulunamadı.")
                continue

            print("\nEn küçük 3 anormal değer:")
            print(
                abnormal.nsmallest(3, "snr_L1")[columns]
                .to_string(index=False)
            )

            print("\nEn büyük 3 anormal değer:")
            print(
                abnormal.nlargest(3, "snr_L1")[columns]
                .to_string(index=False)
            )

        except Exception as e:
            print(f"HATA: {e}")

print("\nİNCELEME TAMAMLANDI.")
