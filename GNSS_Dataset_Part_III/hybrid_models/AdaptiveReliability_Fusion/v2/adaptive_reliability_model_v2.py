from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC


# ==================================================
# ADAPTIVE RELIABILITY FUSION - MODEL V2
# ==================================================

SEED = 42


# RF için sınırlı hiperparametre arama alanı
RF_CANDIDATES = [
    {
        "n_estimators": 400,
        "max_depth": None,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
    },
    {
        "n_estimators": 400,
        "max_depth": 20,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
    },
    {
        "n_estimators": 400,
        "max_depth": None,
        "min_samples_leaf": 3,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
    },
    {
        "n_estimators": 400,
        "max_depth": 20,
        "min_samples_leaf": 3,
        "max_features": "sqrt",
        "class_weight": "balanced_subsample",
    },
]


# SVM için hiperparametre arama alanı
SVM_CANDIDATES = [
    {
        "C": 0.1,
        "kernel": "rbf",
        "gamma": "scale",
        "class_weight": "balanced",
    },
    {
        "C": 1.0,
        "kernel": "rbf",
        "gamma": "scale",
        "class_weight": "balanced",
    },
    {
        "C": 10.0,
        "kernel": "rbf",
        "gamma": "scale",
        "class_weight": "balanced",
    },
    {
        "C": 1.0,
        "kernel": "rbf",
        "gamma": "auto",
        "class_weight": "balanced",
    },
]


def create_random_forest(params=None):
    params = params or RF_CANDIDATES[0]

    return RandomForestClassifier(
        **params,
        random_state=SEED,
        n_jobs=-1,
    )


def create_svm(params=None):
    params = params or SVM_CANDIDATES[1]

    return SVC(
        **params,
        probability=False,
        random_state=SEED,
    )


def reliability_fusion(
    rf_probabilities,
    svm_probabilities,
    rf_weight,
    svm_weight,
):
    return (
        rf_weight * rf_probabilities
        + svm_weight * svm_probabilities
    )
