from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score,
    average_precision_score, confusion_matrix, classification_report
)

from src.jammertest.common.data_loader import load_dataset
from src.jammertest.adaptive_reliability.v1.adaptive_reliability_model import (
    create_random_forest, create_svm, align_probabilities,
    calculate_reliability_weights, reliability_fusion
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
INNER_FOLDS = 3
CLASS_IDS = np.array([0, 1, 2])
CLASS_NAMES = ["JAMMING", "SPOOFING", "JAMMING+SPOOFING"]


def preprocess_train_test(X_train, X_test):
    imputer = SimpleImputer(strategy="median")
    X_train_imp = imputer.fit_transform(X_train)
    X_test_imp = imputer.transform(X_test)
    scaler = StandardScaler()
    return (
        X_train_imp,
        X_test_imp,
        scaler.fit_transform(X_train_imp),
        scaler.transform(X_test_imp)
    )


def check_group_separation(train_groups, test_groups):
    overlap = set(train_groups).intersection(set(test_groups))
    if overlap:
        raise ValueError(f"Grup sizintisi: {overlap}")


def main():
    print("Jammertest Group B yukleniyor...")
    data = load_dataset(feature_group="B")

    X = np.asarray(data["X"], dtype=float)
    y = np.asarray(data["y"], dtype=int)
    groups = np.asarray(data["groups"]).astype(str)
    folds = np.asarray(data["folds"], dtype=int)
    metadata = data["metadata"].reset_index(drop=True)

    if X.shape[1] != 14:
        raise ValueError(f"14 ozellik bekleniyordu: {X.shape[1]}")
    if set(np.unique(y)) != set(CLASS_IDS):
        raise ValueError("Uc sinifin tamami bulunmuyor.")
    if len(np.unique(groups)) != 18 or len(np.unique(folds)) != 18:
        raise ValueError("18 senaryo ve 18 LOSO kati bekleniyor.")

    print("X:", X.shape)
    print("Senaryo:", len(np.unique(groups)))
    print("Sinif sayilari:", dict(zip(*np.unique(y, return_counts=True))))

    all_predictions = []
    fold_results = []

    for outer_fold in sorted(np.unique(folds)):
        print(f"\n{'=' * 60}\nADAPTIVE RELIABILITY | LOSO {outer_fold}/18")

        train_idx = np.where(folds != outer_fold)[0]
        test_idx = np.where(folds == outer_fold)[0]

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train, groups_test = groups[train_idx], groups[test_idx]

        check_group_separation(groups_train, groups_test)

        if set(np.unique(y_train)) != set(CLASS_IDS):
            raise ValueError(f"LOSO {outer_fold}: egitimde uc sinif yok.")

        inner_cv = StratifiedGroupKFold(
            n_splits=INNER_FOLDS, shuffle=True, random_state=SEED
        )
        rf_oof = np.full((len(y_train), 3), np.nan)
        svm_oof = np.full((len(y_train), 3), np.nan)
        validation_count = np.zeros(len(y_train), dtype=int)

        for inner_no, (itr, iva) in enumerate(
            inner_cv.split(X_train, y_train, groups_train), start=1
        ):
            check_group_separation(groups_train[itr], groups_train[iva])
            if set(np.unique(y_train[itr])) != set(CLASS_IDS):
                raise ValueError(
                    f"LOSO {outer_fold}, ic kat {inner_no}: uc sinifli egitim yok."
                )

            Xtr_tree, Xva_tree, Xtr_scaled, Xva_scaled = preprocess_train_test(
                X_train[itr], X_train[iva]
            )

            rf = create_random_forest()
            svm = create_svm()
            rf.fit(Xtr_tree, y_train[itr])
            svm.fit(Xtr_scaled, y_train[itr])

            rf_oof[iva] = align_probabilities(rf, Xva_tree)
            svm_oof[iva] = align_probabilities(svm, Xva_scaled)
            validation_count[iva] += 1

            print(f"  Ic kat {inner_no}/{INNER_FOLDS} tamamlandi.")

        if not np.all(validation_count == 1):
            raise ValueError("Ic OOF kayitlari eksik veya tekrarli.")
        if np.isnan(rf_oof).any() or np.isnan(svm_oof).any():
            raise ValueError("Ic OOF olasiliklarinda NaN var.")

        rw, sw, rr, sr = calculate_reliability_weights(
            y_train, rf_oof, svm_oof
        )
        print(f"RF OOF BA={rr:.4f} | SVM OOF BA={sr:.4f}")
        print(f"RF agirlik={rw:.4f} | SVM agirlik={sw:.4f}")

        Xtr_tree, Xte_tree, Xtr_scaled, Xte_scaled = preprocess_train_test(
            X_train, X_test
        )

        rf_final = create_random_forest()
        svm_final = create_svm()
        rf_final.fit(Xtr_tree, y_train)
        svm_final.fit(Xtr_scaled, y_train)

        rf_prob = align_probabilities(rf_final, Xte_tree)
        svm_prob = align_probabilities(svm_final, Xte_scaled)
        fused_prob = reliability_fusion(rf_prob, svm_prob, rw, sw)
        fused_pred = np.argmax(fused_prob, axis=1)

        fold_results.append({
            "fold": int(outer_fold),
            "test_scenario": str(np.unique(groups_test)[0]),
            "test_records": len(test_idx),
            "rf_inner_oof_balanced_accuracy": rr,
            "svm_inner_oof_balanced_accuracy": sr,
            "rf_weight": rw,
            "svm_weight": sw
        })

        output = metadata.iloc[test_idx].copy().reset_index(drop=True)
        output["fold"] = int(outer_fold)
        output["true_label"] = y_test
        output["rf_prediction"] = np.argmax(rf_prob, axis=1)
        output["svm_prediction"] = np.argmax(svm_prob, axis=1)
        output["fused_prediction"] = fused_pred

        for c, name in enumerate(CLASS_NAMES):
            output[f"rf_prob_{name}"] = rf_prob[:, c]
            output[f"svm_prob_{name}"] = svm_prob[:, c]
            output[f"fused_prob_{name}"] = fused_prob[:, c]

        all_predictions.append(output)
        print(f"LOSO {outer_fold} tamamlandi; test kaydi={len(test_idx)}")

    predictions = pd.concat(all_predictions, ignore_index=True)
    results = pd.DataFrame(fold_results)

    if len(predictions) != len(y):
        raise ValueError("OOF tahmin sayisi veri setiyle uyusmuyor.")
    if predictions.duplicated(subset=["scenario", "source_file", "source_record_index"]).any():
        raise ValueError("Bir kayit birden fazla kez test edilmis.")

    yt = predictions["true_label"].to_numpy(dtype=int)
    yp = predictions["fused_prediction"].to_numpy(dtype=int)
    prob = predictions[
        [f"fused_prob_{name}" for name in CLASS_NAMES]
    ].to_numpy(dtype=float)

    overall = {
        "model": "AdaptiveReliability-Fusion",
        "dataset": "Jammertest_Group_B",
        "records": len(yt),
        "scenarios": len(np.unique(groups)),
        "accuracy": accuracy_score(yt, yp),
        "balanced_accuracy": balanced_accuracy_score(yt, yp),
        "macro_precision": precision_score(
            yt, yp, labels=CLASS_IDS, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            yt, yp, labels=CLASS_IDS, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            yt, yp, labels=CLASS_IDS, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            yt, yp, labels=CLASS_IDS, average="weighted", zero_division=0
        ),
        "macro_roc_auc_ovr": roc_auc_score(
            yt, prob, labels=CLASS_IDS, multi_class="ovr", average="macro"
        ),
        "macro_average_precision": average_precision_score(
            np.eye(3)[yt], prob, average="macro"
        )
    }

    results.to_csv(
        OUTPUT_DIR / "adaptive_reliability_jammertest_fold_results.csv",
        index=False, encoding="utf-8-sig"
    )
    predictions.to_csv(
        OUTPUT_DIR / "adaptive_reliability_jammertest_oof_predictions.csv",
        index=False, encoding="utf-8-sig"
    )
    pd.DataFrame([overall]).to_csv(
        OUTPUT_DIR / "adaptive_reliability_jammertest_overall_metrics.csv",
        index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(
        confusion_matrix(yt, yp, labels=CLASS_IDS),
        index=CLASS_NAMES, columns=CLASS_NAMES
    ).to_csv(
        OUTPUT_DIR / "adaptive_reliability_jammertest_confusion_matrix.csv",
        encoding="utf-8-sig"
    )

    print("\nBIRLESIK 18-LOSO OOF SONUCLARI")
    for key, value in overall.items():
        print(f"{key}: {value}")
    print("\nSinif raporu:")
    print(classification_report(
        yt, yp, labels=CLASS_IDS,
        target_names=CLASS_NAMES, zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(yt, yp, labels=CLASS_IDS))
    print("Sonuclar:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
