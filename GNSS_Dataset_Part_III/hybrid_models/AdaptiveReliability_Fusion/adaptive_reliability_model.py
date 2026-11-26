import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import balanced_accuracy_score


# ==================================================
# 1. RANDOM FOREST MODELİ
# ==================================================

def create_random_forest():

    return RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )


# ==================================================
# 2. SVM MODELİ
# ==================================================

def create_svm():

    return SVC(
        C=1.0,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=42
    )


# ==================================================
# 3. MODEL GÜVENİLİRLİK HESAPLAMA
# ==================================================

def calculate_reliability_weights(
    y_true,
    rf_probabilities,
    svm_probabilities
):

    rf_predictions = (
        rf_probabilities >= 0.5
    ).astype(int)

    svm_predictions = (
        svm_probabilities >= 0.5
    ).astype(int)

    rf_reliability = balanced_accuracy_score(
        y_true,
        rf_predictions
    )

    svm_reliability = balanced_accuracy_score(
        y_true,
        svm_predictions
    )

    total = rf_reliability + svm_reliability

    if total == 0:
        return 0.5, 0.5

    rf_weight = rf_reliability / total
    svm_weight = svm_reliability / total

    return rf_weight, svm_weight


# ==================================================
# 4. GÜVENİLİRLİK AĞIRLIKLI FÜZYON
# ==================================================

def reliability_fusion(
    rf_probabilities,
    svm_probabilities,
    rf_weight,
    svm_weight
):

    fused_probabilities = (
        rf_weight * rf_probabilities
        +
        svm_weight * svm_probabilities
    )

    return fused_probabilities