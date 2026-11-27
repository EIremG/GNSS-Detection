import sys
import json
from datetime import datetime
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from adaptive_reliability_model_v2 import (
    RF_CANDIDATES,
    SVM_CANDIDATES,
    create_random_forest,
    create_svm,
    reliability_fusion,
)

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
HYBRID_DIR = BASE_DIR.parent
COMMON_DIR = HYBRID_DIR / "00_Common"

import sys
sys.path.insert(0, str(COMMON_DIR))

from data_loader import load_dataset
from preprocessing import preprocess_fold

SEED = 42
OUTER_FOLDS = 4
OOF_FOLDS = 3
SELECTION_FOLDS = 3

POSITIVE_LABEL = 1  # JAMMING
WEIGHT_GRID = np.linspace(0.0, 1.0, 21)
THRESHOLD_GRID = np.linspace(0.05, 0.95, 91)


def create_group_calibrated_svm(X, y, groups, params):
    """SVM olas?l?klar?n? yaln?zca grup bazl? CV ile kalibre eder."""

    calibration_cv = StratifiedGroupKFold(
        n_splits=OOF_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    calibration_splits = list(
        calibration_cv.split(X, y, groups)
    )

    for fold_number, (fit_idx, calibration_idx) in enumerate(
        calibration_splits, start=1
    ):
        fit_groups = set(groups[fit_idx])
        calibration_groups = set(groups[calibration_idx])

        if fit_groups.intersection(calibration_groups):
            raise RuntimeError(
                f"SVM kalibrasyon kat? {fold_number}: grup s?z?nt?s?."
            )

        if len(np.unique(y[fit_idx])) < 2:
            raise RuntimeError(
                f"SVM kalibrasyon kat? {fold_number}: e?itim s?n?f? eksik."
            )

        if len(np.unique(y[calibration_idx])) < 2:
            raise RuntimeError(
                f"SVM kalibrasyon kat? {fold_number}: do?rulama s?n?f? eksik."
            )

    # ?n i?leme her kalibrasyon kat?nda yaln?zca o kat?n e?itim
    # b?l?m?ne fit edilir.
    svm_pipeline = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        create_svm(params),
    )

    calibrated_svm = CalibratedClassifierCV(
        estimator=svm_pipeline,
        method="sigmoid",
        cv=calibration_splits,
        ensemble=False,
        n_jobs=-1,
    )

    calibrated_svm.fit(X, y)
    return calibrated_svm



def select_best_params(X, y, groups, candidates, model_type):
    """Hiperparametreleri yalnızca verilen eğitim verisindeki grouped CV ile seçer."""

    cv = StratifiedGroupKFold(
        n_splits=SELECTION_FOLDS,
        shuffle=True,
        random_state=SEED,
    )

    candidate_scores = []

    for candidate_index, params in enumerate(candidates):
        fold_scores = []

        for train_idx, val_idx in cv.split(X, y, groups):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
                continue

            processed = preprocess_fold(X_train, X_val)

            X_train_tree = processed["X_train_tree"]
            X_val_tree = processed["X_test_tree"]
            X_train_scaled = processed["X_train_scaled"]
            X_val_scaled = processed["X_test_scaled"]

            if model_type == "rf":
                model = create_random_forest(params)
                model.fit(X_train_tree, y_train)
                probabilities = model.predict_proba(X_val_tree)[:, 1]
            else:
                model = create_svm(params)
                model.fit(X_train_scaled, y_train)
                probabilities = model.decision_function(X_val_scaled)

            fold_scores.append(
                average_precision_score(y_val, probabilities)
            )

        if not fold_scores:
            raise RuntimeError(
                f"{model_type} aday {candidate_index}: geçerli iç kat oluşmadı."
            )

        candidate_scores.append(float(np.mean(fold_scores)))

    best_index = int(np.argmax(candidate_scores))

    return candidates[best_index], candidate_scores


def choose_fusion_parameters(y_true, rf_oof, svm_oof):
    """OOF tahminlerinden füzyon ağırlığını ve F1 eşiğini seçer."""

    best_weight = 0.5
    best_ap = -1.0
    best_probabilities = None

    for rf_weight in WEIGHT_GRID:
        svm_weight = 1.0 - rf_weight

        fused = reliability_fusion(
            rf_oof,
            svm_oof,
            rf_weight,
            svm_weight,
        )

        ap = average_precision_score(y_true, fused)

        if ap > best_ap:
            best_ap = float(ap)
            best_weight = float(rf_weight)
            best_probabilities = fused.copy()

    best_threshold = 0.5
    best_f1 = -1.0
    best_precision = 0.0

    for threshold in THRESHOLD_GRID:
        predictions = (best_probabilities >= threshold).astype(int)

        precision = precision_score(
            y_true, predictions, zero_division=0
        )
        recall = recall_score(
            y_true, predictions, zero_division=0
        )
        f1 = f1_score(
            y_true, predictions, zero_division=0
        )

        # Eşit F1 durumunda precision daha yüksek olan eşiği tercih et.
        if (f1 > best_f1) or (
            np.isclose(f1, best_f1) and precision > best_precision
        ):
            best_f1 = float(f1)
            best_precision = float(precision)
            best_threshold = float(threshold)

    return (
        best_weight,
        1.0 - best_weight,
        best_threshold,
        best_ap,
        best_f1,
    )


def most_common_params(param_list):
    """OOF eğitimlerinde seçilen parametrelerin en sık seçilenini döndürür."""

    serialized = [json.dumps(p, sort_keys=True) for p in param_list]
    selected = Counter(serialized).most_common(1)[0][0]
    return json.loads(selected)


def main():
    print("=" * 70)
    print("ADAPTIVE RELIABILITY FUSION - PROTOCOL V2")
    print("=" * 70)

    X, y, groups, folds = load_dataset()

    X = np.asarray(X)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    folds = np.asarray(folds).astype(int)

    print(f"Veri boyutu: {X.shape}")
    print(f"Sınıflar: {dict(zip(*np.unique(y, return_counts=True)))}")
    print(f"Grup sayısı: {len(np.unique(groups))}")
    print(f"Dış katlar: {sorted(np.unique(folds).tolist())}")

    run_id = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output_dir = BASE_DIR / "results_protocol_v2" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)

    all_results = []
    all_predictions = []
    run_config = {
        "protocol": "nested_grouped_oof_fusion_v2",
        "seed": SEED,
        "outer_folds": OUTER_FOLDS,
        "oof_folds": OOF_FOLDS,
        "selection_folds": SELECTION_FOLDS,
        "positive_class": "JAMMING",
        "positive_label": POSITIVE_LABEL,
        "rf_candidates": RF_CANDIDATES,
        "svm_candidates": SVM_CANDIDATES,
        "weight_grid": WEIGHT_GRID.tolist(),
        "threshold_grid": THRESHOLD_GRID.tolist(),
        "dataset_shape": list(X.shape),
    }

    for outer_fold in sorted(np.unique(folds)):
        print("\n" + "=" * 70)
        print(f"DIŞ KAT {outer_fold}")
        print("=" * 70)

        train_idx = np.where(folds != outer_fold)[0]
        test_idx = np.where(folds == outer_fold)[0]

        X_train, y_train = X[train_idx], y[train_idx]
        groups_train = groups[train_idx]

        X_test, y_test = X[test_idx], y[test_idx]

        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            raise RuntimeError(f"Dış kat {outer_fold}: sınıf eksik.")

        oof_cv = StratifiedGroupKFold(
            n_splits=OOF_FOLDS,
            shuffle=True,
            random_state=SEED,
        )

        rf_oof = np.full(len(y_train), np.nan)
        svm_oof = np.full(len(y_train), np.nan)

        rf_selected_params = []
        svm_selected_params = []

        for oof_number, (oof_train_idx, oof_val_idx) in enumerate(
            oof_cv.split(X_train, y_train, groups_train), start=1
        ):
            print(f"\nDış kat {outer_fold} | OOF {oof_number}/{OOF_FOLDS}")

            X_oof_train = X_train[oof_train_idx]
            y_oof_train = y_train[oof_train_idx]
            groups_oof_train = groups_train[oof_train_idx]

            X_oof_val = X_train[oof_val_idx]
            y_oof_val = y_train[oof_val_idx]

            if set(groups_oof_train).intersection(
                set(groups_train[oof_val_idx])
            ):
                raise RuntimeError("OOF grup sızıntısı tespit edildi.")

            if len(np.unique(y_oof_train)) < 2 or len(np.unique(y_oof_val)) < 2:
                raise RuntimeError("OOF katında sınıf eksik.")

            print("  RF hiperparametre seçimi...")
            rf_params, rf_scores = select_best_params(
                X_oof_train,
                y_oof_train,
                groups_oof_train,
                RF_CANDIDATES,
                "rf",
            )

            print("  SVM hiperparametre seçimi...")
            svm_params, svm_scores = select_best_params(
                X_oof_train,
                y_oof_train,
                groups_oof_train,
                SVM_CANDIDATES,
                "svm",
            )

            rf_selected_params.append(rf_params)
            svm_selected_params.append(svm_params)

            print(f"  RF seçimi: {rf_params}")
            print(f"  SVM seçimi: {svm_params}")

            processed = preprocess_fold(X_oof_train, X_oof_val)

            X_fit_tree = processed["X_train_tree"]
            X_val_tree = processed["X_test_tree"]
            X_fit_scaled = processed["X_train_scaled"]
            X_val_scaled = processed["X_test_scaled"]

            rf_model = create_random_forest(rf_params)
            rf_model.fit(X_fit_tree, y_oof_train)
            rf_oof[oof_val_idx] = rf_model.predict_proba(X_val_tree)[:, 1]

            svm_model = create_group_calibrated_svm(
                X_oof_train,
                y_oof_train,
                groups_oof_train,
                svm_params,
            )
            svm_oof[oof_val_idx] = svm_model.predict_proba(X_oof_val)[:, 1]

        if np.isnan(rf_oof).any() or np.isnan(svm_oof).any():
            raise RuntimeError("OOF tahminlerinde boş değer kaldı.")

        rf_weight, svm_weight, threshold, oof_ap, oof_f1 = (
            choose_fusion_parameters(y_train, rf_oof, svm_oof)
        )

        print("\nOOF füzyon seçimi:")
        print(f"  RF ağırlığı: {rf_weight:.3f}")
        print(f"  SVM ağırlığı: {svm_weight:.3f}")
        print(f"  Karar eşiği: {threshold:.3f}")
        print(f"  OOF PR-AUC: {oof_ap:.4f}")
        print(f"  OOF F1: {oof_f1:.4f}")

        final_rf_params = most_common_params(rf_selected_params)
        final_svm_params = most_common_params(svm_selected_params)

        print("\nDış eğitim verisiyle son modeller eğitiliyor...")

        processed = preprocess_fold(X_train, X_test)

        X_final_tree = processed["X_train_tree"]
        X_test_tree = processed["X_test_tree"]
        X_final_scaled = processed["X_train_scaled"]
        X_test_scaled = processed["X_test_scaled"]

        final_rf = create_random_forest(final_rf_params)
        final_rf.fit(X_final_tree, y_train)
        rf_test_prob = final_rf.predict_proba(X_test_tree)[:, 1]

        final_svm = create_group_calibrated_svm(
            X_train,
            y_train,
            groups_train,
            final_svm_params,
        )
        svm_test_prob = final_svm.predict_proba(X_test)[:, 1]

        fused_test_prob = reliability_fusion(
            rf_test_prob,
            svm_test_prob,
            rf_weight,
            svm_weight,
        )

        y_pred = (fused_test_prob >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).ravel()

        result = {
            "Outer Fold": int(outer_fold),
            "Accuracy": accuracy_score(y_test, y_pred),
            "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
            "Precision_JAMMING": precision_score(
                y_test, y_pred, zero_division=0
            ),
            "Recall_JAMMING": recall_score(
                y_test, y_pred, zero_division=0
            ),
            "F1_JAMMING": f1_score(
                y_test, y_pred, zero_division=0
            ),
            "ROC_AUC": roc_auc_score(y_test, fused_test_prob),
            "PR_AUC": average_precision_score(y_test, fused_test_prob),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "RF_Weight": rf_weight,
            "SVM_Weight": svm_weight,
            "Threshold": threshold,
            "OOF_PR_AUC": oof_ap,
            "OOF_F1": oof_f1,
            "RF_Params": json.dumps(final_rf_params, sort_keys=True),
            "SVM_Params": json.dumps(final_svm_params, sort_keys=True),
        }

        all_results.append(result)

        for local_index, original_index in enumerate(test_idx):
            all_predictions.append({
                "Original_Index": int(original_index),
                "Outer_Fold": int(outer_fold),
                "y_true": int(y_test[local_index]),
                "rf_probability": float(rf_test_prob[local_index]),
                "svm_probability": float(svm_test_prob[local_index]),
                "fused_probability": float(fused_test_prob[local_index]),
                "y_pred": int(y_pred[local_index]),
                "threshold": threshold,
                "rf_weight": rf_weight,
                "svm_weight": svm_weight,
            })

        print("\nDIŞ TEST SONUÇLARI:")
        for key, value in result.items():
            print(f"  {key}: {value}")

    results_df = pd.DataFrame(all_results)
    predictions_df = pd.DataFrame(all_predictions)

    results_df.to_csv(
        output_dir / "adaptive_reliability_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    predictions_df.to_csv(
        output_dir / "adaptive_reliability_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    run_config["completed_at"] = datetime.now().isoformat()
    run_config["results_directory"] = str(output_dir)

    with open(output_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 70)
    print("ADAPTIVE RELIABILITY FUSION V2 TAMAMLANDI")
    print(f"Sonuç klasörü: {output_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()







