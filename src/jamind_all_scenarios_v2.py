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

FEATURES = ["jamInd_01", "jamInd_02"]
WINDOW = 2
MIN_RECORDS = 60


def load_scenario(scenario):
    files = list(ROOT.rglob("mon_rf.csv"))
    matches = [
        f for f in files
        if f.parent.name.strip().lower() == scenario.strip().lower()
    ]

    if not matches:
        print(f"[BULUNAMADI] {scenario}")
        return None

    df = pd.read_csv(matches[0], low_memory=False)

    required = ["real_time"] + FEATURES
    if not all(c in df.columns for c in required):
        print(f"[EKSİK SÜTUN] {scenario}")
        return None

    df["real_time"] = pd.to_datetime(
        df["real_time"], errors="coerce"
    )

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["real_time"])
    return df.sort_values("real_time").reset_index(drop=True)


def window_data(df, start, end):
    return df[
        (df["real_time"] >= start) &
        (df["real_time"] < end)
    ]


def get_stats(df, feature):
    values = df[feature].dropna()

    if values.empty:
        return None

    return {
        "count": len(values),
        "mean": values.mean(),
        "median": values.median(),
        "std": values.std(),
        "min": values.min(),
        "max": values.max()
    }


def compare(before, after, feature):
    b = get_stats(before, feature)
    a = get_stats(after, feature)

    if b is None or a is None:
        return None

    change = (
        (a["mean"] - b["mean"]) / abs(b["mean"]) * 100
        if b["mean"] != 0 else np.nan
    )

    return {
        "before_count": b["count"],
        "after_count": a["count"],
        "before_mean": b["mean"],
        "after_mean": a["mean"],
        "before_median": b["median"],
        "after_median": a["median"],
        "before_std": b["std"],
        "after_std": a["std"],
        "change_percent": change
    }


results = []
summaries = []

for scenario, (start_clock, end_clock) in SCENARIOS.items():

    print("\n" + "=" * 60)
    print("SENARYO:", scenario)

    df = load_scenario(scenario)

    if df is None or df.empty:
        continue

    date = df["real_time"].iloc[0].normalize()

    attack_start = pd.Timestamp(
        f"{date.date()} {start_clock}"
    )
    attack_end = pd.Timestamp(
        f"{date.date()} {end_clock}"
    )

    print("Veri başlangıcı:", df["real_time"].min())
    print("Veri bitişi:", df["real_time"].max())
    print("Saldırı başlangıcı:", attack_start)
    print("Saldırı bitişi:", attack_end)

    attack_data = window_data(df, attack_start, attack_end)

    # Önce saldırı başlangıcını kontrol et
    before = window_data(
        df,
        attack_start - pd.Timedelta(minutes=WINDOW),
        attack_start
    )
    after = window_data(
        df,
        attack_start,
        attack_start + pd.Timedelta(minutes=WINDOW)
    )

    method = None

    if len(before) >= MIN_RECORDS and len(after) >= MIN_RECORDS:
        method = "ATTACK_START"

    else:
        # Başlangıç penceresi yoksa saldırı bitişini kontrol et
        before = window_data(
            df,
            attack_end - pd.Timedelta(minutes=WINDOW),
            attack_end
        )
        after = window_data(
            df,
            attack_end,
            attack_end + pd.Timedelta(minutes=WINDOW)
        )

        if len(before) >= MIN_RECORDS and len(after) >= MIN_RECORDS:
            method = "ATTACK_END"

        elif len(attack_data) >= MIN_RECORDS * 2:
            # Saldırı içindeki ilk ve son iki dakikayı karşılaştır
            first_time = attack_data["real_time"].min()
            last_time = attack_data["real_time"].max()

            before = window_data(
                attack_data,
                first_time,
                first_time + pd.Timedelta(minutes=WINDOW)
            )

            after = window_data(
                attack_data,
                last_time - pd.Timedelta(minutes=WINDOW),
                last_time + pd.Timedelta(seconds=1)
            )

            if len(before) >= MIN_RECORDS and len(after) >= MIN_RECORDS:
                method = "ATTACK_INTERNAL_TREND"

    print("Analiz yöntemi:", method or "YETERLİ VERİ YOK")
    print("Saldırı içindeki kayıt:", len(attack_data))

    for feature in FEATURES:

        if method:
            result = compare(before, after, feature)

            if result:
                results.append({
                    "scenario": scenario,
                    "method": method,
                    "feature": feature,
                    **result
                })

                print(
                    f"{feature}: "
                    f"önce={result['before_mean']:.2f}, "
                    f"sonra={result['after_mean']:.2f}, "
                    f"değişim=%{result['change_percent']:.2f}"
                )

        s = get_stats(attack_data, feature)

        if s:
            summaries.append({
                "scenario": scenario,
                "feature": feature,
                **s
            })


comparison_df = pd.DataFrame(results)
summary_df = pd.DataFrame(summaries)

comparison_df.to_csv(
    REPORTS / "jamind_all_scenarios_v2.csv",
    index=False
)

summary_df.to_csv(
    REPORTS / "jamind_attack_summary.csv",
    index=False
)

print("\n========== KARŞILAŞTIRMA SONUÇLARI ==========")
print(comparison_df.to_string(index=False) if not comparison_df.empty
      else "Geçerli karşılaştırma bulunamadı.")

print("\n========== SALDIRI İSTATİSTİKLERİ ==========")
print(summary_df.to_string(index=False) if not summary_df.empty
      else "Saldırı verisi bulunamadı.")

print("\nRaporlar reports klasörüne kaydedildi.")
