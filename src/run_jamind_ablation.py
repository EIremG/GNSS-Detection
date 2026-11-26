import json
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
)

from xgboost import XGBClassifier


# ============================================================
# PATHS AND EXPERIMENT SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed" / "model_ready"
FOLD_FILE = ROOT / "reports" / "loso_fold_summary.csv"

OUTPUT_DIR = ROOT / "reports" / "ablation_jamInd"

BASELINE_FILE = (
    ROOT / "reports" / "model_results" / "loso_overall_metrics.csv"
)

RANDOM_STATE = 42

CLASSES = [
    "JAMMING",
    "JAMMING+SPOOFING",
    "SPOOFING",
]

CLASS_TO_ID = {
    name: index for index, name in enumerate(CLASSES)
}

ID_TO_CLASS = {
    index: name for name, index in CLASS_TO_ID.items()
}

JAMIND_FEATURES = [
    "jamInd_01",
    "jamInd_02",
]

FEATURES_A = [
    "agcCnt_01",
    "agcCnt_02",
    "antPower_01",
    "antPower_02",
    "jamInd_01",
    "jamInd_02",
    "jammingState_01",
    "jammingState_02",
    "magI_01",
    "magI_02",
    "magQ_01",
    "magQ_02",
    "noisePerMS_01",
    "noisePerMS_02",
    "ofsI_01",
    "ofsI_02",
    "ofsQ_01",
    "ofsQ_02",
]

FEATURES_B = [
    "agcCnt_01",
    "agcCnt_02",
    "jamInd_01",
    "jamInd_02",
    "magI_01",
    "magI_02",
    "magQ_01",
    "magQ_02",
    "noisePerMS_01",
    "noisePerMS_02",
    "ofsI_01",
    "ofsI_02",
    "ofsQ_01",
    "ofsQ_02",
]

IDENTITY = [
    "scenario",
    "class",
    "real_time",
    "source_record_index",
]


# ============================================================
# MODELS: SAME SETTINGS AS ORIGINAL LOSO BASELINE
# ============================================================

def make_models():

    rf = RandomForestClassifier(
        n_estimators=300,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    svm = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            C=1.0,
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ))
    ])

    xgb = XGBClassifier(
        objective="multi:softmax",
        num_class=3,
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=0,
    )

    return {
        "RandomForest": rf,
        "SVM": svm,
        "XGBoost": xgb,
    }


# ============================================================
# DATA VALIDATION
# ============================================================

def check_dataset(df, name, features):

    required = IDENTITY + features

    missing_columns = [
        col for col in required if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{name}: eksik sütunlar: {missing_columns}"
        )

    if df[IDENTITY].isnull().any().any():
        raise ValueError(
            f"{name}: kimlik sütunlarında eksik değer var."
        )

    if not set(df["class"].astype(str).unique()).issubset(
        set(CLASSES)
    ):
        raise ValueError(
            f"{name}: beklenmeyen sınıf etiketi bulundu."
        )

    X = df[features].copy()

    for col in features:
        X[col] = pd.to_numeric(X[col], errors="raise")

    values = X.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            f"{name}: özelliklerde NaN veya sonsuz değer var."
        )

    return X


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(y_true, y_pred):

    overall = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="macro",
            zero_division=0,
        ),
        "weighted_f1": f1_score(
            y_true,
            y_pred,
            labels=CLASSES,
            average="weighted",
            zero_division=0,
        ),
    }

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=CLASSES,
            zero_division=0,
        )
    )

    class_metrics = []

    for i, class_name in enumerate(CLASSES):
        class_metrics.append({
            "class": class_name,
            "precision": precision[i],
            "recall": recall[i],
            "f1": f1[i],
            "support": int(support[i]),
        })

    return overall, class_metrics


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("JAMIND ABLATION EXPERIMENT")
    print("=" * 75)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Çıktı klasörü zaten mevcut: {OUTPUT_DIR}\n"
            "Önceki sonuçların üzerine yazılmasını önlemek için "
            "deney durduruldu."
        )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    A = pd.read_csv(
        DATA_DIR / "group_A_18_features.csv"
    )

    B = pd.read_csv(
        DATA_DIR / "group_B_14_features.csv"
    )

    X_A = check_dataset(A, "Group A", FEATURES_A)
    X_B = check_dataset(B, "Group B", FEATURES_B)

    if not A[IDENTITY].equals(B[IDENTITY]):
        raise ValueError(
            "Group A ve Group B kayıt sıraları/kimlikleri "
            "eşleşmiyor."
        )

    if len(A) != 28613 or len(B) != 28613:
        raise ValueError(
            "Model-ready kayıt sayısı 28613 değil."
        )

    if A["scenario"].nunique() != 18:
        raise ValueError(
            "18 senaryo bekleniyordu."
        )

    # --------------------------------------------------------
    # Verify original and ablated feature sets
    # --------------------------------------------------------

    FEATURES_A_ABLATED = [
        f for f in FEATURES_A
        if f not in JAMIND_FEATURES
    ]

    FEATURES_B_ABLATED = [
        f for f in FEATURES_B
        if f not in JAMIND_FEATURES
    ]

    if len(FEATURES_A_ABLATED) != 16:
        raise ValueError("Group A ablasyon özelliği 16 değil.")

    if len(FEATURES_B_ABLATED) != 12:
        raise ValueError("Group B ablasyon özelliği 12 değil.")

    if not all(f in FEATURES_A for f in JAMIND_FEATURES):
        raise ValueError("Group A jamInd sütunları eksik.")

    if not all(f in FEATURES_B for f in JAMIND_FEATURES):
        raise ValueError("Group B jamInd sütunları eksik.")

    # --------------------------------------------------------
    # Load validated LOSO fold plan
    # --------------------------------------------------------

    fold_plan = pd.read_csv(FOLD_FILE)

    if len(fold_plan) != 18:
        raise ValueError("18 LOSO fold bekleniyordu.")

    if set(fold_plan["test_scenario"]) != set(
        A["scenario"].unique()
    ):
        raise ValueError(
            "LOSO planı ile veri senaryoları eşleşmiyor."
        )

    if fold_plan["test_scenario"].duplicated().any():
        raise ValueError(
            "Bir senaryo birden fazla test fold'unda bulunuyor."
        )

    # --------------------------------------------------------
    # Prepare four feature sets
    # --------------------------------------------------------

    experiments = [
        (
            "Group_A_with_jamInd",
            A,
            X_A,
            FEATURES_A,
        ),
        (
            "Group_A_without_jamInd",
            A,
            X_A[FEATURES_A_ABLATED],
            FEATURES_A_ABLATED,
        ),
        (
            "Group_B_with_jamInd",
            B,
            X_B,
            FEATURES_B,
        ),
        (
            "Group_B_without_jamInd",
            B,
            X_B[FEATURES_B_ABLATED],
            FEATURES_B_ABLATED,
        ),
    ]

    print("\nVERİ KONTROLLERİ BAŞARILI")
    print("Kayıt sayısı:", len(A))
    print("Senaryo sayısı:", A["scenario"].nunique())
    print("LOSO fold:", len(fold_plan))

    for name, _, _, features in experiments:
        print(f"{name}: {len(features)} özellik")

    # --------------------------------------------------------
    # Create output folder only after validation
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    all_overall = []
    all_class_metrics = []
    all_fold_metrics = []
    all_predictions = []
    all_confusions = []

    # --------------------------------------------------------
    # Run experiments
    # --------------------------------------------------------

    for group_name, df, X, feature_names in experiments:

        print("\n" + "=" * 75)
        print(group_name, "-", len(feature_names), "özellik")
        print("=" * 75)

        y = df["class"].astype(str).to_numpy()
        scenarios = df["scenario"].to_numpy()

        for model_name, model_template in make_models().items():

            print("\nModel:", model_name)

            oof_predictions = np.empty(
                len(df), dtype=object
            )
            oof_predictions[:] = None

            fold_results = []

            for _, row in fold_plan.iterrows():

                fold_id = row["fold"]
                test_scenario = row["test_scenario"]

                test_mask = scenarios == test_scenario
                train_mask = ~test_mask

                X_train = X.loc[train_mask]
                X_test = X.loc[test_mask]

                y_train = y[train_mask]
                y_test = y[test_mask]

                if len(X_test) == 0:
                    raise ValueError(
                        f"{fold_id}: test kaydı bulunamadı."
                    )

                if set(np.unique(y_train)) != set(CLASSES):
                    raise ValueError(
                        f"{fold_id}: eğitim sınıfları eksik."
                    )

                if len(np.unique(y_test)) != 1:
                    raise ValueError(
                        f"{fold_id}: test senaryosu tek sınıflı değil."
                    )

                model = copy.deepcopy(model_template)

                # XGBoost: class weights from training data only
                if model_name == "XGBoost":

                    y_train_encoded = np.array([
                        CLASS_TO_ID[v] for v in y_train
                    ])

                    sample_weights = compute_sample_weight(
                        class_weight="balanced",
                        y=y_train_encoded,
                    )

                    model.fit(
                        X_train,
                        y_train_encoded,
                        sample_weight=sample_weights,
                    )

                    pred_encoded = model.predict(X_test)

                    y_pred = np.array([
                        ID_TO_CLASS[int(v)]
                        for v in pred_encoded
                    ])

                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)

                oof_predictions[test_mask] = y_pred

                fold_metric, _ = calculate_metrics(
                    y_test, y_pred
                )

                fold_results.append({
                    "group": group_name,
                    "model": model_name,
                    "fold": fold_id,
                    "test_scenario": test_scenario,
                    "test_class": y_test[0],
                    "test_records": len(y_test),
                    **fold_metric,
                })

                print(
                    f"  {fold_id} | {test_scenario} | "
                    f"kayıt={len(y_test)} | "
                    f"Accuracy={fold_metric['accuracy']:.4f}"
                )

            # ------------------------------------------------
            # OOF validation
            # ------------------------------------------------

            if any(v is None for v in oof_predictions):
                raise ValueError(
                    f"{group_name}/{model_name}: "
                    "eksik OOF tahmini."
                )

            # ------------------------------------------------
            # Aggregate OOF metrics
            # ------------------------------------------------

            overall, class_metrics = calculate_metrics(
                y, oof_predictions
            )

            all_overall.append({
                "group": group_name,
                "feature_count": len(feature_names),
                "model": model_name,
                "records": len(df),
                **overall,
            })

            for item in class_metrics:
                all_class_metrics.append({
                    "group": group_name,
                    "model": model_name,
                    **item,
                })

            all_fold_metrics.extend(fold_results)

            # ------------------------------------------------
            # OOF predictions
            # ------------------------------------------------

            pred_df = df[IDENTITY].copy()
            pred_df["group"] = group_name
            pred_df["model"] = model_name
            pred_df["y_true"] = y
            pred_df["y_pred"] = oof_predictions
            pred_df["correct"] = (
                pred_df["y_true"] == pred_df["y_pred"]
            )

            all_predictions.append(pred_df)

            # ------------------------------------------------
            # Confusion matrix
            # ------------------------------------------------

            cm = confusion_matrix(
                y,
                oof_predictions,
                labels=CLASSES,
            )

            for i, actual_class in enumerate(CLASSES):
                for j, predicted_class in enumerate(CLASSES):
                    all_confusions.append({
                        "group": group_name,
                        "model": model_name,
                        "actual_class": actual_class,
                        "predicted_class": predicted_class,
                        "count": int(cm[i, j]),
                    })

            print("\n  BİRLEŞTİRİLMİŞ OOF SONUCU")
            print("  Accuracy:", round(overall["accuracy"], 4))
            print(
                "  Balanced Accuracy:",
                round(overall["balanced_accuracy"], 4),
            )
            print("  Macro-F1:", round(overall["macro_f1"], 4))
            print("  Weighted-F1:", round(overall["weighted_f1"], 4))

    # --------------------------------------------------------
    # Save detailed reports
    # --------------------------------------------------------

    overall_df = pd.DataFrame(all_overall)
    class_df = pd.DataFrame(all_class_metrics)
    fold_df = pd.DataFrame(all_fold_metrics)

    prediction_df = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    confusion_df = pd.DataFrame(all_confusions)

    overall_df = overall_df.sort_values(
        ["macro_f1", "balanced_accuracy"],
        ascending=False,
    )

    overall_df.to_csv(
        OUTPUT_DIR / "ablation_overall_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    class_df.to_csv(
        OUTPUT_DIR / "ablation_class_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fold_df.to_csv(
        OUTPUT_DIR / "ablation_fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    prediction_df.to_csv(
        OUTPUT_DIR / "ablation_oof_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    confusion_df.to_csv(
        OUTPUT_DIR / "ablation_confusion_matrices.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Direct with/without jamInd comparison
    # --------------------------------------------------------

    comparison_rows = []

    metric_names = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
    ]

    for base_group in ["Group_A", "Group_B"]:

        with_name = base_group + "_with_jamInd"
        without_name = base_group + "_without_jamInd"

        for model_name in [
            "RandomForest",
            "SVM",
            "XGBoost",
        ]:

            with_row = overall_df[
                (overall_df["group"] == with_name)
                & (overall_df["model"] == model_name)
            ].iloc[0]

            without_row = overall_df[
                (overall_df["group"] == without_name)
                & (overall_df["model"] == model_name)
            ].iloc[0]

            result = {
                "base_group": base_group,
                "model": model_name,
                "features_with_jamInd": int(
                    with_row["feature_count"]
                ),
                "features_without_jamInd": int(
                    without_row["feature_count"]
                ),
            }

            for metric in metric_names:
                result[f"{metric}_with_jamInd"] = (
                    with_row[metric]
                )
                result[f"{metric}_without_jamInd"] = (
                    without_row[metric]
                )
                result[f"{metric}_delta_without_minus_with"] = (
                    without_row[metric] - with_row[metric]
                )

            comparison_rows.append(result)

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_df.to_csv(
        OUTPUT_DIR / "ablation_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Compare control reruns with the original baseline
    # --------------------------------------------------------

    if BASELINE_FILE.exists():

        baseline_df = pd.read_csv(BASELINE_FILE)

        reproduction_rows = []

        for baseline_group, current_group in [
            ("Group_A", "Group_A_with_jamInd"),
            ("Group_B", "Group_B_with_jamInd"),
        ]:

            for model_name in [
                "RandomForest",
                "SVM",
                "XGBoost",
            ]:

                old = baseline_df[
                    (baseline_df["group"] == baseline_group)
                    & (baseline_df["model"] == model_name)
                ]

                new = overall_df[
                    (overall_df["group"] == current_group)
                    & (overall_df["model"] == model_name)
                ]

                if len(old) != 1 or len(new) != 1:
                    continue

                old = old.iloc[0]
                new = new.iloc[0]

                row = {
                    "group": baseline_group,
                    "model": model_name,
                }

                for metric in metric_names:
                    old_value = float(old[metric])
                    new_value = float(new[metric])

                    row[f"{metric}_original_baseline"] = old_value
                    row[f"{metric}_control_rerun"] = new_value
                    row[f"{metric}_difference"] = (
                        new_value - old_value
                    )

                reproduction_rows.append(row)

        pd.DataFrame(reproduction_rows).to_csv(
            OUTPUT_DIR / "baseline_reproduction_check.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # --------------------------------------------------------
    # Manifest
    # --------------------------------------------------------

    manifest = {
        "experiment": "Jammertest 2024 jamInd ablation",
        "validation": "Leave-One-Scenario-Out",
        "fold_count": 18,
        "record_count": 28613,
        "class_names": CLASSES,
        "removed_features": JAMIND_FEATURES,
        "feature_groups": {
            "Group_A_with_jamInd": FEATURES_A,
            "Group_A_without_jamInd": FEATURES_A_ABLATED,
            "Group_B_with_jamInd": FEATURES_B,
            "Group_B_without_jamInd": FEATURES_B_ABLATED,
        },
        "models": [
            "RandomForest",
            "SVM",
            "XGBoost",
        ],
        "random_state": RANDOM_STATE,
        "hyperparameter_tuning": False,
        "xgboost_class_weights": (
            "Balanced sample weights calculated from each training fold"
        ),
        "metrics": metric_names,
        "raw_data_modified": False,
        "baseline_parameters_reused": True,
    }

    with open(
        OUTPUT_DIR / "ablation_manifest.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            manifest,
            f,
            ensure_ascii=False,
            indent=4,
        )

    print("\n" + "=" * 75)
    print("ABLASYON DENEYİ TAMAMLANDI")
    print("=" * 75)

    print("Çıktı klasörü:", OUTPUT_DIR)
    print("\nKarşılaştırma tablosu:")
    print(
        comparison_df[
            [
                "base_group",
                "model",
                "macro_f1_with_jamInd",
                "macro_f1_without_jamInd",
                "macro_f1_delta_without_minus_with",
            ]
        ].to_string(index=False)
    )

    print("\nToplam deney:", len(overall_df))
    print("Toplam fold eğitimi:", len(fold_df))
    print("Toplam OOF tahmini:", len(prediction_df))


if __name__ == "__main__":
    main()
