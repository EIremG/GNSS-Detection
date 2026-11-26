from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

SCENARIOS = {
    "1.10.4": ("14:00:00", "14:40:00"),
    "1.10.6": ("09:00:00", "10:00:00"),
    "1.11.7": ("14:30:00", "15:45:00"),
    "custom 1": ("14:00:00", "16:00:00"),
    "custom 2": ("15:00:00", "16:00:00"),
    "1.11.8": ("14:30:00", "15:45:00"),
}

JAM = ["jamInd_01", "jamInd_02"]

RF = [
    "agcCnt_01", "agcCnt_02",
    "noisePerMS_01", "noisePerMS_02",
    "magI_01", "magI_02",
    "magQ_01", "magQ_02",
    "ofsI_01", "ofsI_02",
    "ofsQ_01", "ofsQ_02"
]

files = list(ROOT.rglob("mon_rf.csv"))
rows = []

for scenario, (start_clock, end_clock) in SCENARIOS.items():

    matches = [
        f for f in files
        if f.parent.name.strip().lower() == scenario.lower()
    ]

    if not matches:
        continue

    df = pd.read_csv(matches[0], low_memory=False)

    if "real_time" not in df.columns:
        continue

    df["real_time"] = pd.to_datetime(
        df["real_time"], errors="coerce"
    )

    available = [
        c for c in JAM + RF if c in df.columns
    ]

    for c in available:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["real_time"])
    df = df.sort_values("real_time")

    date = df["real_time"].iloc[0].normalize()
    start = pd.Timestamp(f"{date.date()} {start_clock}")
    end = pd.Timestamp(f"{date.date()} {end_clock}")

    attack = df[
        (df["real_time"] >= start) &
        (df["real_time"] < end)
    ].copy()

    # Aynı zaman damgasındaki kayıtları ortalama ile
    # tekilleştirerek fark hesabını düzenli zaman sırasına al.
    attack = (
        attack.groupby("real_time")[available]
        .mean()
        .sort_index()
    )

    print(f"\n{scenario}: {len(attack)} zaman kaydı")

    for jam in JAM:
        if jam not in attack.columns:
            continue

        for rf in RF:
            if rf not in attack.columns:
                continue

            pair = attack[[jam, rf]].dropna()

            if len(pair) < 30:
                continue

            if pair[jam].nunique() < 2 or pair[rf].nunique() < 2:
                continue

            raw_p = pair[jam].corr(pair[rf], method="pearson")
            raw_s = pair[jam].corr(pair[rf], method="spearman")

            diff = pair.diff().dropna()

            if len(diff) < 20:
                continue

            if diff[jam].nunique() < 2 or diff[rf].nunique() < 2:
                continue

            diff_p = diff[jam].corr(diff[rf], method="pearson")
            diff_s = diff[jam].corr(diff[rf], method="spearman")

            rows.append({
                "scenario": scenario,
                "jam_feature": jam,
                "rf_feature": rf,
                "records": len(pair),
                "raw_pearson": raw_p,
                "raw_spearman": raw_s,
                "diff_pearson": diff_p,
                "diff_spearman": diff_s
            })

result = pd.DataFrame(rows)

if not result.empty:

    result.to_csv(
        REPORTS / "jamind_differenced_correlations.csv",
        index=False
    )

    summary = (
        result.groupby(["jam_feature", "rf_feature"])
        .agg(
            scenario_count=("scenario", "nunique"),
            raw_pearson_median=("raw_pearson", "median"),
            diff_pearson_median=("diff_pearson", "median"),
            raw_spearman_median=("raw_spearman", "median"),
            diff_spearman_median=("diff_spearman", "median")
        )
        .reset_index()
    )

    summary.to_csv(
        REPORTS / "jamind_differenced_summary.csv",
        index=False
    )

    print("\n======= İLK FARK KORELASYON ÖZETİ =======")
    print(
        summary.sort_values(
            "diff_spearman_median",
            key=lambda x: x.abs(),
            ascending=False
        ).to_string(index=False)
    )

    print("\nRaporlar:")
    print(REPORTS / "jamind_differenced_correlations.csv")
    print(REPORTS / "jamind_differenced_summary.csv")

else:
    print("Yeterli korelasyon verisi bulunamadı.")

print("\nANALİZ TAMAMLANDI.")
