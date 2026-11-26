
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("data/raw/zenodo_v3")
OUT = Path("reports")

# Senaryo adları ve saldırı başlangıç saatleri
SCENARIOS = {
    "1.10.4": "14:00",
    "1.10.6": "09:00",
    "1.11.7": "15:45",
    "custom 1": "14:00",
    "custom 2": "15:00",
    "1.11.8": "14:30",
}

COLUMNS = ["jamInd_01", "jamInd_02"]
WINDOW = 2

results = []

for scenario, attack_time in SCENARIOS.items():

    files = [
        f for f in ROOT.rglob("mon_rf.csv")
        if f.parent.name == scenario
    ]

    if not files:
        print(f"Dosya bulunamadı: {scenario}")
        continue

    df = pd.read_csv(files[0], low_memory=False)
    df["real_time"] = pd.to_datetime(
        df["real_time"], errors="coerce"
    )
    df = df.dropna(subset=["real_time"])

    hour, minute = map(int, attack_time.split(":"))

    start = (
        df["real_time"].dt.normalize().iloc[0]
        + pd.Timedelta(hours=hour, minutes=minute)
    )

    periods = {
        "before": (
            start - pd.Timedelta(minutes=WINDOW),
            start
        ),
        "after": (
            start,
            start + pd.Timedelta(minutes=WINDOW)
        )
    }

    for col in COLUMNS:

        stats = {}

        for period, (a, b) in periods.items():

            values = df.loc[
                df["real_time"].between(
                    a, b, inclusive="left"
                ),
                col
            ].dropna()

            stats[period] = {
                "count": len(values),
                "mean": values.mean(),
                "median": values.median(),
                "std": values.std()
            }

        before = stats["before"]
        after = stats["after"]

        change = (
            (after["mean"] - before["mean"])
            / before["mean"] * 100
            if before["mean"] != 0 else float("nan")
        )

        results.append({
            "scenario": scenario,
            "feature": col,
            "before_count": before["count"],
            "after_count": after["count"],
            "before_mean": before["mean"],
            "after_mean": after["mean"],
            "before_median": before["median"],
            "after_median": after["median"],
            "before_std": before["std"],
            "after_std": after["std"],
            "change_percent": change
        })

result = pd.DataFrame(results)

OUT.mkdir(exist_ok=True)

result.to_csv(
    OUT / "jamind_all_scenarios.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n=== TÜM JAMMING SENARYOLARI ===")
print(result.round(2).to_string(index=False))

# Grafik
if not result.empty:

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for ax, feature in zip(axes, COLUMNS):

        subset = result[result["feature"] == feature]

        x = range(len(subset))
        width = 0.35

        ax.bar(
            [i - width/2 for i in x],
            subset["before_mean"],
            width,
            label="Önce"
        )

        ax.bar(
            [i + width/2 for i in x],
            subset["after_mean"],
            width,
            label="Sonra"
        )

        ax.set_title(feature)
        ax.set_xticks(list(x))
        ax.set_xticklabels(
            subset["scenario"],
            rotation=45,
            ha="right"
        )
        ax.set_ylabel("Ortalama")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        OUT / "jamind_all_scenarios.png",
        dpi=180
    )
    plt.show()

print("\nRaporlar oluşturuldu:")
print("reports/jamind_all_scenarios.csv")
print("reports/jamind_all_scenarios.png")
