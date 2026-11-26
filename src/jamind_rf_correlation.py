from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

SCENARIOS = {
    "1.10.4": ("14:00:00", "14:40:00"),
    "1.10.6": ("09:00:00", "10:00:00"),
    "1.11.7": ("14:30:00", "15:45:00"),
    "custom 1": ("14:00:00", "16:00:00"),
    "custom 2": ("15:00:00", "16:00:00"),
    "1.11.8": ("14:30:00", "15:45:00"),
}

JAM_FEATURES = ["jamInd_01", "jamInd_02"]

RF_FEATURES = [
    "agcCnt_01", "agcCnt_02",
    "antPower_01", "antPower_02",
    "noisePerMS_01", "noisePerMS_02",
    "magI_01", "magI_02",
    "magQ_01", "magQ_02",
    "ofsI_01", "ofsI_02",
    "ofsQ_01", "ofsQ_02",
]

files = list(ROOT.rglob("mon_rf.csv"))
results = []
summary = []

print("\nJAMIND - RF KORELASYON ANALIZI")
print("=" * 65)

for scenario, (start_clock, end_clock) in SCENARIOS.items():

    matches = [
        f for f in files
        if f.parent.name.strip().lower() == scenario.lower()
    ]

    if not matches:
        print(f"\n{scenario}: DOSYA BULUNAMADI")
        continue

    df = pd.read_csv(matches[0], low_memory=False)

    required = ["real_time"] + JAM_FEATURES
    if not all(c in df.columns for c in required):
        print(f"\n{scenario}: GEREKLİ SÜTUN EKSİK")
        continue

    df["real_time"] = pd.to_datetime(
        df["real_time"], errors="coerce"
    )

    for col in JAM_FEATURES + RF_FEATURES:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["real_time"])
    df = df.sort_values("real_time")

    date = df["real_time"].iloc[0].normalize()
    start = pd.Timestamp(f"{date.date()} {start_clock}")
    end = pd.Timestamp(f"{date.date()} {end_clock}")

    attack = df[
        (df["real_time"] >= start) &
        (df["real_time"] < end)
    ].copy()

    print(f"\n{scenario}: {len(attack)} saldırı kaydı")

    if len(attack) < 30:
        print("Yetersiz veri, atlandı.")
        continue

    available_rf = [c for c in RF_FEATURES if c in attack.columns]

    for jam in JAM_FEATURES:

        for rf in available_rf:

            pair = attack[[jam, rf]].dropna()

            if len(pair) < 30:
                continue

            # Sabit sütunlarda korelasyon hesaplanamaz
            if pair[jam].nunique() < 2 or pair[rf].nunique() < 2:
                continue

            pearson = pair[jam].corr(pair[rf], method="pearson")
            spearman = pair[jam].corr(pair[rf], method="spearman")

            results.append({
                "scenario": scenario,
                "jam_feature": jam,
                "rf_feature": rf,
                "count": len(pair),
                "pearson": pearson,
                "spearman": spearman
            })

            print(
                f"  {jam:12s} - {rf:15s} "
                f"P={pearson:+.3f} S={spearman:+.3f}"
            )

result_df = pd.DataFrame(results)

if not result_df.empty:

    result_df.to_csv(
        REPORTS / "jamind_rf_correlations.csv",
        index=False
    )

    # Senaryo bazında korelasyonların medyanı
    aggregate = (
        result_df
        .groupby(["jam_feature", "rf_feature"])
        .agg(
            scenario_count=("scenario", "nunique"),
            median_pearson=("pearson", "median"),
            median_spearman=("spearman", "median"),
            min_pearson=("pearson", "min"),
            max_pearson=("pearson", "max"),
            median_records=("count", "median")
        )
        .reset_index()
    )

    aggregate.to_csv(
        REPORTS / "jamind_rf_correlation_summary.csv",
        index=False
    )

    print("\n\n========== SENARYOLAR ARASI ÖZET ==========")
    print(
        aggregate.sort_values(
            "median_spearman",
            key=lambda x: x.abs(),
            ascending=False
        ).to_string(index=False)
    )

    print("\nKaydedildi:")
    print(REPORTS / "jamind_rf_correlations.csv")
    print(REPORTS / "jamind_rf_correlation_summary.csv")

else:
    print("\nKorelasyon hesaplanamadı. Sütunları ve verileri kontrol et.")

print("\nANALİZ TAMAMLANDI.")
