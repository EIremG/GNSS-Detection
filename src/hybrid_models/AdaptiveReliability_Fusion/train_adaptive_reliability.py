import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from adaptive_reliability_model import (
    create_random_forest,
    create_svm,
    reliability_fusion
)


# ==================================================
# 1. KLASÖR VE VERİ YOLLARI
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
HYBRID_DIR = BASE_DIR.parent
COMMON_DIR = HYBRID_DIR / "00_Common"

sys.path.insert(0, str(COMMON_DIR))

from data_loader import load_dataset
from preprocessing import preprocess_fold


OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)


# ==================================================
# 2. AYARLAR
# ==================================================

SEED = 42
INNER_FOLDS = 3
OUTER_FOLDS = 4

# ==================================================
# 3. VERİ SETİNİ YÜKLE
# ==================================================

X, y, groups, folds = load_dataset()

X = X.to_numpy(dtype=float)
y = y.to_numpy(dtype=int)
groups = groups.to_numpy()
folds = folds.to_numpy(dtype=int)

print("\nVeri seti yüklendi.")
print("X boyutu:", X.shape)
print("y boyutu:", y.shape)
print("Grup sayısı:", len(np.unique(groups)))
print("Dış fold sayısı:", len(np.unique(folds)))


# ==================================================
# 4. SONUÇ LİSTELERİ
# ==================================================

all_results = []
all_predictions = []


# ==================================================
# 5. DIŞ FOLD DÖNGÜSÜ
# ==================================================

for outer_fold in sorted(np.unique(folds)):

    print("\n" + "=" * 60)
    print(f"ADAPTIVE RELIABILITY - DIŞ FOLD {outer_fold}")
    print("=" * 60)

    train_idx = np.where(folds != outer_fold)[0]
    test_idx = np.where(folds == outer_fold)[0]

    X_train = X[train_idx]
    y_train = y[train_idx]
    groups_train = groups[train_idx]

    X_test = X[test_idx]
    y_test = y[test_idx]

    print("Eğitim örnekleri:", len(train_idx))
    print("Test örnekleri:", len(test_idx))


    # ==================================================
    # 6. İÇ DOĞRULAMA İLE GÜVENİLİRLİK HESAPLAMA
    # ==================================================

    inner_cv = StratifiedGroupKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=SEED
    )

    rf_oof = np.zeros(len(y_train))
    svm_oof = np.zeros(len(y_train))

    for inner_train_idx, inner_val_idx in inner_cv.split(
        X_train,
        y_train,
        groups_train
    ):
        
        if len(np.unique(y_train[inner_train_idx])) < 2:
           raise ValueError("İç eğitim katında iki sınıf da bulunmalı.")
 
        if len(np.unique(y_train[inner_val_idx])) < 2:
           raise ValueError("İç doğrulama katında iki sınıf da bulunmalı.")

        if set(groups_train[inner_train_idx]) & set(groups_train[inner_val_idx]):
           raise ValueError("Aynı olay grubu iki iç kata bölünmüş!")

        X_inner_train = X_train[inner_train_idx]
        y_inner_train = y_train[inner_train_idx]

        X_inner_val = X_train[inner_val_idx]
        processed = preprocess_fold(
            X_inner_train,
            X_inner_val
        )

        X_inner_train_tree = processed["X_train_tree"]
        X_inner_val_tree = processed["X_test_tree"]

        X_inner_train_scaled = processed["X_train_scaled"]
        X_inner_val_scaled = processed["X_test_scaled"]

        rf_model = create_random_forest()
        svm_model = create_svm()

        rf_model.fit(X_inner_train_tree, y_inner_train)
        svm_model.fit(X_inner_train_scaled, y_inner_train)

        rf_oof[inner_val_idx] = rf_model.predict_proba(
        X_inner_val_tree
        )[:, 1]

        svm_oof[inner_val_idx] = svm_model.predict_proba(
        X_inner_val_scaled
        )[:, 1]

        

    # ==================================================
    # 7. GÜVENİLİRLİK AĞIRLIKLARI
    # ==================================================

    from sklearn.metrics import balanced_accuracy_score

    rf_oof_pred = (rf_oof >= 0.5).astype(int)
    svm_oof_pred = (svm_oof >= 0.5).astype(int)

    rf_reliability = balanced_accuracy_score(
        y_train,
        rf_oof_pred
    )

    svm_reliability = balanced_accuracy_score(
        y_train,
        svm_oof_pred
    )

    total_reliability = rf_reliability + svm_reliability

    if total_reliability == 0:
        rf_weight = 0.5
        svm_weight = 0.5
    else:
        rf_weight = rf_reliability / total_reliability
        svm_weight = svm_reliability / total_reliability

    print("\nRF güvenilirliği:", rf_reliability)
    print("SVM güvenilirliği:", svm_reliability)

    print("RF ağırlığı:", rf_weight)
    print("SVM ağırlığı:", svm_weight)


    # ==================================================
    # 8. DIŞ EĞİTİM VERİSİYLE MODELLERİ EĞİT
    # ==================================================

    processed = preprocess_fold(
    X_train,
    X_test
)

    X_train_tree = processed["X_train_tree"]
    X_test_tree = processed["X_test_tree"]

    X_train_scaled = processed["X_train_scaled"]
    X_test_scaled = processed["X_test_scaled"]

    rf_final = create_random_forest()
    svm_final = create_svm()
    rf_final.fit(X_train_tree, y_train)
    svm_final.fit(X_train_scaled, y_train)

    rf_test_prob = rf_final.predict_proba(
    X_test_tree
    )[:, 1]

    svm_test_prob = svm_final.predict_proba(
    X_test_scaled
    )[:, 1]


    # ==================================================
    # 9. RELIABILITY FUSION
    # ==================================================

    fused_prob = reliability_fusion(
        rf_test_prob,
        svm_test_prob,
        rf_weight,
        svm_weight
    )

    fused_pred = (fused_prob >= 0.5).astype(int)


    # ==================================================
    # 10. DEĞERLENDİRME
    # ==================================================

    metrics = {
        "Model": f"AdaptiveReliability Fold {outer_fold}",
        "Accuracy": accuracy_score(y_test, fused_pred),
        "Balanced Accuracy": balanced_accuracy_score(y_test, fused_pred),
        "Precision": precision_score(
            y_test, fused_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, fused_pred, zero_division=0
        ),
        "F1": f1_score(
            y_test, fused_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, fused_prob),
        "PR-AUC": average_precision_score(y_test, fused_prob),
        "RF Weight": rf_weight,
        "SVM Weight": svm_weight
    }

    all_results.append(metrics)

    print("\nFold sonuçları:")

    for metric, value in metrics.items():
        print(f"{metric}: {value}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, fused_pred))


    # ==================================================
    # 11. TAHMİNLERİ KAYDET
    # ==================================================

    fold_predictions = pd.DataFrame({
        "fold": outer_fold,
        "true_label": y_test,
        "rf_probability": rf_test_prob,
        "svm_probability": svm_test_prob,
        "fused_probability": fused_prob,
        "fused_prediction": fused_pred
    })

    all_predictions.append(fold_predictions)

    print(f"\nDış fold {outer_fold} tamamlandı.")


# ==================================================
# 12. TÜM SONUÇLARI KAYDET
# ==================================================

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT_DIR / "adaptive_reliability_results.csv",
    index=False,
    encoding="utf-8-sig"
)

predictions_df = pd.concat(
    all_predictions,
    ignore_index=True
)

predictions_df.to_csv(
    OUTPUT_DIR / "adaptive_reliability_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("TÜM DIŞ FOLD EĞİTİMLERİ TAMAMLANDI")
print("=" * 60)

print("\nOrtalama sonuçlar:")
print(
    results_df.drop(columns=["Model"]).mean(numeric_only=True)
)

print("\nSonuçlar kaydedildi:", OUTPUT_DIR)