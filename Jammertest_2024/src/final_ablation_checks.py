from pathlib import Path
import pandas as pd

ROOT = Path.cwd()
INPUT = ROOT / "reports" / "ablation_jamInd" / "ablation_oof_predictions.csv"
OUT = ROOT / "reports" / "ablation_jamInd"

print("Ablasyon sonuçları okunuyor...")
df = pd.read_csv(INPUT, dtype={"source_record_index": str})

required = {
    "scenario", "source_record_index", "group",
    "model", "y_true", "y_pred", "correct"
}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Eksik sütunlar: {missing}")

svm = df[df["model"] == "SVM"].copy()
svm["correct"] = svm["correct"].astype(str).str.lower().map(
    {"true": True, "false": False, "1": True, "0": False}
)

key = ["scenario", "source_record_index"]

# -------------------------------------------------
# 1. Group A - Group B tahmin eşitliği
# -------------------------------------------------
comparisons = [
    ("jamInd dahil", "Group_A_with_jamInd", "Group_B_with_jamInd"),
    ("jamInd hariç", "Group_A_without_jamInd", "Group_B_without_jamInd"),
]

equivalence_rows = []

for name, group_a, group_b in comparisons:
    a = svm[svm["group"] == group_a][key + ["y_true", "y_pred"]].copy()
    b = svm[svm["group"] == group_b][key + ["y_true", "y_pred"]].copy()

    if a.duplicated(key).any() or b.duplicated(key).any():
        raise ValueError(f"{name}: Tekrarlanan kayıt anahtarı bulundu.")

    merged = a.merge(
        b, on=key, how="outer",
        suffixes=("_A", "_B"), indicator=True
    )

    matched = merged[merged["_merge"] == "both"]
    same = (
        (matched["y_true_A"] == matched["y_true_B"]) &
        (matched["y_pred_A"] == matched["y_pred_B"])
    )

    equivalence_rows.append({
        "comparison": name,
        "group_A_records": len(a),
        "group_B_records": len(b),
        "matched_records": len(matched),
        "only_in_one_group": len(merged) - len(matched),
        "identical_predictions": int(same.sum()),
        "different_predictions": int((~same).sum()),
        "all_predictions_identical": (
            len(a) == len(b) == len(matched) and bool(same.all())
        )
    })

equivalence = pd.DataFrame(equivalence_rows)
equivalence.to_csv(
    OUT / "svm_prediction_equivalence.csv",
    index=False, encoding="utf-8-sig"
)

print("\n=== 1. SVM GROUP A - GROUP B TAHMİN EŞİTLİĞİ ===")
print(equivalence.to_string(index=False))

# -------------------------------------------------
# 2. Senaryo bazında jamInd etkisi
# -------------------------------------------------
scenario_rows = []

pairs = [
    ("Group A", "Group_A_with_jamInd", "Group_A_without_jamInd"),
    ("Group B", "Group_B_with_jamInd", "Group_B_without_jamInd"),
]

for label, with_group, without_group in pairs:
    with_df = svm[svm["group"] == with_group].copy()
    without_df = svm[svm["group"] == without_group].copy()

    with_stats = (
        with_df.groupby("scenario")
        .agg(
            records_with=("correct", "size"),
            accuracy_with=("correct", "mean"),
            true_class=("y_true", "first")
        )
        .reset_index()
    )

    without_stats = (
        without_df.groupby("scenario")
        .agg(
            records_without=("correct", "size"),
            accuracy_without=("correct", "mean"),
            true_class_without=("y_true", "first")
        )
        .reset_index()
    )

    result = with_stats.merge(without_stats, on="scenario", how="outer")

    if result.isna().any().any():
        raise ValueError(f"{label}: Senaryo eşleştirmesinde eksik kayıt var.")

    if not (result["true_class"] == result["true_class_without"]).all():
        raise ValueError(f"{label}: Senaryo sınıfları eşleşmiyor.")

    if not (result["records_with"] == result["records_without"]).all():
        raise ValueError(f"{label}: Senaryo kayıt sayıları eşleşmiyor.")

    result["comparison"] = label
    result["true_class"] = result["true_class"]
    result["accuracy_delta"] = (
        result["accuracy_without"] - result["accuracy_with"]
    )

    result["effect"] = result["accuracy_delta"].apply(
        lambda x: "İyileşti" if x > 1e-12
        else ("Geriledi" if x < -1e-12 else "Değişmedi")
    )

    scenario_rows.append(result)

scenario_results = pd.concat(scenario_rows, ignore_index=True)

scenario_results = scenario_results[
    [
        "comparison", "scenario", "true_class",
        "records_with", "accuracy_with",
        "accuracy_without", "accuracy_delta", "effect"
    ]
]

scenario_results.to_csv(
    OUT / "svm_scenario_comparison.csv",
    index=False, encoding="utf-8-sig"
)

print("\n=== 2. SENARYO BAZINDA SVM PERFORMANSI ===")
print(scenario_results.to_string(
    index=False,
    formatters={
        "accuracy_with": "{:.4f}".format,
        "accuracy_without": "{:.4f}".format,
        "accuracy_delta": "{:+.4f}".format
    }
))

print("\n=== 3. SENARYO ETKİSİ ÖZETİ ===")
summary = (
    scenario_results.groupby(["comparison", "effect"])
    .size()
    .unstack(fill_value=0)
)
print(summary.to_string())

print("\n=== GENEL KONTROL ===")
print(f"SVM toplam OOF kayıtları: {len(svm):,}")
print(f"Karşılaştırılan senaryo sayısı: {scenario_results['scenario'].nunique()}")

print("\nOLUŞTURULAN RAPORLAR:")
print(OUT / "svm_prediction_equivalence.csv")
print(OUT / "svm_scenario_comparison.csv")
print("\nSON KONTROLLER TAMAMLANDI.")
