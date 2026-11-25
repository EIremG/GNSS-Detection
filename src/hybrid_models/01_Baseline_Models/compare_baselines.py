from pathlib import Path
import pandas as pd

project = Path(__file__).resolve().parents[1]
results = project / "05_Results"

files = {
    "Random Forest": "random_forest_fold_results.csv",
    "SVM": "svm_fold_results.csv",
    "XGBoost": "xgboost_fold_results.csv"
}

metrics = [
    "accuracy",
    "balanced_accuracy",
    "jamming_precision",
    "jamming_recall",
    "jamming_f1",
    "macro_f1",
    "pr_auc",
    "roc_auc"
]

tables = []

for model_name, filename in files.items():
    df = pd.read_csv(results / filename)
    averages = df[metrics].mean()
    row = {"model": model_name}
    row.update(averages.to_dict())
    tables.append(row)

comparison = pd.DataFrame(tables)
comparison.to_csv(
    results / "baseline_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n--- BASELINE MODEL KARSILASTIRMASI ---")
print(comparison.round(4).to_string(index=False))
print("\nKaydedildi:", results / "baseline_comparison.csv")
