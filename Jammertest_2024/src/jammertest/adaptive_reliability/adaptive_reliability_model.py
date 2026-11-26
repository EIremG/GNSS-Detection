import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import balanced_accuracy_score


CLASS_IDS = np.array([0, 1, 2])


def create_random_forest():
    return RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )


def create_svm():
    return SVC(
        C=1.0,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42
    )


def align_probabilities(model, X):
    """Model olasılıklarını sabit [0, 1, 2] sınıf sırasına getirir."""
    raw = model.predict_proba(X)
    aligned = np.zeros((len(X), len(CLASS_IDS)), dtype=float)

    for column, class_id in enumerate(model.classes_):
        aligned[:, int(class_id)] = raw[:, column]

    return aligned


def calculate_reliability_weights(y_true, rf_probabilities, svm_probabilities):
    """İç OOF tahminlerinden çok sınıflı dengeli doğruluk ağırlıkları."""
    rf_pred = np.argmax(rf_probabilities, axis=1)
    svm_pred = np.argmax(svm_probabilities, axis=1)

    rf_score = balanced_accuracy_score(y_true, rf_pred)
    svm_score = balanced_accuracy_score(y_true, svm_pred)

    scores = np.maximum(np.array([rf_score, svm_score]), 1e-8)
    weights = scores / scores.sum()

    return float(weights[0]), float(weights[1]), float(rf_score), float(svm_score)


def reliability_fusion(rf_probabilities, svm_probabilities, rf_weight, svm_weight):
    fused = (
        rf_weight * rf_probabilities
        + svm_weight * svm_probabilities
    )

    row_sums = fused.sum(axis=1, keepdims=True)
    return fused / np.clip(row_sums, 1e-12, None)
