import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

# Klasörler
BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"

all_predictions = []

# Dört fold tahminini birleştir
for fold in range(1, 5):

    file_path = RESULTS_DIR / f"predictions_fold_{fold}.csv"

    data = pd.read_csv(file_path)

    all_predictions.append(data)

    print(f"Fold {fold}: {len(data)} örnek yüklendi.")

predictions = pd.concat(all_predictions, ignore_index=True)

# Sütunları al
y_true = predictions["true_label"].astype(int).to_numpy()

neural_prob = predictions[
    "neural_jamming_probability"
].to_numpy()

hybrid_prob = predictions[
    "hybrid_jamming_probability"
].to_numpy()

# 0.5 eşik değeriyle sınıflandır
neural_pred = (neural_prob >= 0.5).astype(int)
hybrid_pred = (hybrid_prob >= 0.5).astype(int)


def evaluate(name, y_true, y_pred, y_prob):

    print("\n" + "=" * 50)
    print(name)
    print("=" * 50)

    print("Accuracy:", accuracy_score(y_true, y_pred))
    print("Balanced Accuracy:", balanced_accuracy_score(y_true, y_pred))
    print("Precision:", precision_score(y_true, y_pred, zero_division=0))
    print("Recall:", recall_score(y_true, y_pred, zero_division=0))
    print("F1:", f1_score(y_true, y_pred, zero_division=0))
    print("ROC-AUC:", roc_auc_score(y_true, y_prob))
    print("PR-AUC:", average_precision_score(y_true, y_prob))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        target_names=["SPOOFING", "JAMMING"],
        zero_division=0
    ))


evaluate(
    "TriFuse Neural - Birleştirilmiş Dış Fold Sonuçları",
    y_true,
    neural_pred,
    neural_prob
)

evaluate(
    "TriFuse + XGBoost - Birleştirilmiş Dış Fold Sonuçları",
    y_true,
    hybrid_pred,
    hybrid_prob
)

# Birleştirilmiş tahminleri kaydet
predictions.to_csv(
    RESULTS_DIR / "trifuse_all_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nToplam örnek sayısı:", len(predictions))
print("Birleştirilmiş tahminler kaydedildi.")