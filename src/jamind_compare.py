
from pathlib import Path
import pandas as pd

# Veri setinin ana klasörü
ROOT = Path("data/raw/zenodo_v3")

# İncelenecek senaryo
SCENARIO = "1.10.6"

# Saldırının başlangıç saati
ATTACK_HOUR = 9
ATTACK_MINUTE = 0

# MON dosyasını bul
files = list(ROOT.rglob("mon_rf.csv"))

file = next(
    (f for f in files if f.parent.name == SCENARIO),
    None
)

if file is None:
    raise FileNotFoundError(
        f"{SCENARIO} senaryosuna ait mon_rf.csv bulunamadı."
    )

print("İncelenen dosya:", file)

# Veriyi oku
df = pd.read_csv(file, low_memory=False)

df["real_time"] = pd.to_datetime(
    df["real_time"], errors="coerce"
)

df = df.dropna(subset=["real_time"])
df = df.sort_values("real_time")

print("\nToplam kayıt:", len(df))
print("Veri başlangıcı:", df["real_time"].min())
print("Veri bitişi:", df["real_time"].max())

# Saldırı başlangıç zamanı
start = (
    df["real_time"].dt.normalize().iloc[0]
    + pd.Timedelta(
        hours=ATTACK_HOUR,
        minutes=ATTACK_MINUTE
    )
)

# Eşit süreli karşılaştırma pencereleri
periods = {
    "Önceki 2 dakika": (
        start - pd.Timedelta(minutes=2),
        start
    ),
    "Sonraki 2 dakika": (
        start,
        start + pd.Timedelta(minutes=2)
    )
}

columns = ["jamInd_01", "jamInd_02"]

print("\nSENARYO:", SCENARIO)
print("SALDIRI BAŞLANGICI:", start)

for col in columns:

    print(f"\n--- {col} ---")

    results = {}

    for name, (a, b) in periods.items():

        s = df.loc[
            df["real_time"].between(
                a, b, inclusive="left"
            ),
            col
        ].dropna()

        results[name] = s

        print(
            f"\n{name}",
            "\nKayıt:", len(s),
            "\nOrtalama:", round(s.mean(), 2),
            "\nMedyan:", round(s.median(), 2),
            "\nStandart sapma:", round(s.std(), 2),
            "\nMinimum:", s.min(),
            "\nMaksimum:", s.max()
        )

    before = results["Önceki 2 dakika"]
    during = results["Sonraki 2 dakika"]

    if before.mean() != 0:
        change = (
            (during.mean() - before.mean())
            / before.mean()
        ) * 100
    else:
        change = float("nan")

    print(
        "\nOrtalama değişim:",
        round(change, 2),
        "%"
    )

print("\nKarşılaştırma tamamlandı.")
