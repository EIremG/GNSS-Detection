
from pathlib import Path
import sys
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from sklearn.preprocessing import StandardScaler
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

# --------------------------------------------------
# DOSYA YOLLARI VE MODÜLLER
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

COMMON_DIR = BASE_DIR.parent / "00_Common"
sys.path.insert(0, str(COMMON_DIR))

from data_loader import load_dataset, DATA_PATH

from kalman_residual import KalmanResidualFeatures
from temporal_model import TemporalResidualHybrid
from lightgbm_head import LightGBMHead


# --------------------------------------------------
# SABİTLER
# --------------------------------------------------

RANDOM_STATE = 42

SEQUENCE_LENGTH = 5
STRIDE = 2

EPOCHS = 20
BATCH_SIZE = 64
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

RESIDUAL_COLUMNS = [
    "nav_prRes_mean",
    "nav_prRes_std",
    "nav_prRes_min",
    "nav_prRes_max"
]

RESULTS_DIR = BASE_DIR / "results_no_rawx"

RAWX_EXCLUDED_FEATURES = [
    "rawx_pr_min",
    "rawx_pr_mean",
    "rawx_pr_std",
    "rawx_cp_mean",
    "rawx_cp_std",
]
RESULTS_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# TEKRARLANABİLİRLİK
# --------------------------------------------------

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------
# KALMAN ÖZELLİKLERİNİ OLUŞTUR
# --------------------------------------------------

def create_kalman_features(
    X,
    groups,
    train_row_indices,
    timestamps
):

    print("\nKalman özellikleri hazırlanıyor...")

    missing_columns = [
        col for col in RESIDUAL_COLUMNS
        if col not in X.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Residual sütunları bulunamadı: {missing_columns}"
        )

    # Yalnızca eğitim satırlarından Kalman medyanlarını öğren.
    kalman = KalmanResidualFeatures()

    kalman.fit(
        X.iloc[train_row_indices][RESIDUAL_COLUMNS].to_numpy(
            dtype=float
        )
    )

    # Her event_group kendi içinde RAWX zamanına göre sıralanır.
    order_table = pd.DataFrame({
        "row_index": np.arange(len(X)),
        "group": groups.to_numpy(),
        "timestamp": timestamps
    })

    order_table = order_table.sort_values(
        ["group", "timestamp"],
        kind="mergesort"
    )

    ordered_indices = order_table[
        "row_index"
    ].to_numpy()

    ordered_residuals = X.iloc[
        ordered_indices
    ][RESIDUAL_COLUMNS].to_numpy(dtype=float)

    ordered_groups = groups.iloc[
        ordered_indices
    ].to_numpy()

    # Gruplar birbirinden bağımsız filtrelenir.
    ordered_kalman = kalman.transform(
        ordered_residuals,
        ordered_groups
    ).to_numpy(dtype=float)

    # Sonuçları orijinal satır sırasına yerleştir.
    kalman_features = np.zeros(
        (len(X), ordered_kalman.shape[1]),
        dtype=float
    )

    kalman_features[ordered_indices] = ordered_kalman

    print(
        "Kalman özellik sayısı:",
        kalman_features.shape[1]
    )

    return kalman_features


# --------------------------------------------------
# EĞİTİM MEDYANLARIYLA EKSİK DEĞER DOLDURMA
# --------------------------------------------------

def prepare_features(
    X,
    kalman_features,
    train_row_indices
):

    original = X.to_numpy(dtype=float)

    # Orijinal özelliklerin medyanlarını sadece
    # eğitim satırlarından hesapla.
    medians = np.nanmedian(
        original[train_row_indices],
        axis=0
    )

    medians = np.where(
        np.isfinite(medians),
        medians,
        0.0
    )

    missing_rows, missing_cols = np.where(
        ~np.isfinite(original)
    )

    original[missing_rows, missing_cols] = (
        medians[missing_cols]
    )

    combined = np.concatenate(
        [original, kalman_features],
        axis=1
    )

    # Ölçekleyiciyi yalnızca eğitim satırlarına fit et.
    scaler = StandardScaler()

    scaler.fit(
        combined[train_row_indices]
    )

    combined = scaler.transform(combined)

    print(
        "Toplam model giriş özelliği:",
        combined.shape[1]
    )

    return combined


# --------------------------------------------------
# 5 SANİYELİK PENCERELER
# --------------------------------------------------

def create_windows(
    features,
    y,
    groups,
    folds,
    timestamps
):

    print("\nZamansal pencereler oluşturuluyor...")

    order_table = pd.DataFrame({
        "row_index": np.arange(len(features)),
        "group": groups.to_numpy(),
        "timestamp": timestamps
    })

    order_table = order_table.sort_values(
        ["group", "timestamp"],
        kind="mergesort"
    )

    ordered_indices = order_table[
        "row_index"
    ].to_numpy()

    X_windows = []
    y_windows = []
    group_windows = []
    fold_windows = []

    ordered_groups = groups.to_numpy()
    ordered_y = y.to_numpy()
    ordered_folds = folds.to_numpy()

    unique_groups = pd.unique(
        ordered_groups[ordered_indices]
    )

    for group in unique_groups:

        indices = ordered_indices[
            ordered_groups[ordered_indices] == group
        ]

        if len(indices) < SEQUENCE_LENGTH:
            continue

        group_labels = np.unique(
            ordered_y[indices]
        )

        group_folds = np.unique(
            ordered_folds[indices]
        )

        if len(group_labels) != 1:
            raise ValueError(
                f"{group} grubunda birden fazla sınıf var."
            )

        if len(group_folds) != 1:
            raise ValueError(
                f"{group} grubu birden fazla fold içinde."
            )

        for start in range(
            0,
            len(indices) - SEQUENCE_LENGTH + 1,
            STRIDE
        ):

            window_indices = indices[
                start:start + SEQUENCE_LENGTH
            ]

            X_windows.append(
                features[window_indices]
            )

            y_windows.append(
                ordered_y[window_indices[0]]
            )

            group_windows.append(group)

            fold_windows.append(
                ordered_folds[window_indices[0]]
            )

    X_windows = np.asarray(
        X_windows,
        dtype=np.float32
    )

    y_windows = np.asarray(
        y_windows,
        dtype=np.int64
    )

    group_windows = np.asarray(
        group_windows
    )

    fold_windows = np.asarray(
        fold_windows,
        dtype=int
    )

    print("Pencere sayısı:", len(X_windows))
    print("Pencere boyutu:", X_windows.shape)
    print(
        "SPOOFING pencereleri:",
        int(np.sum(y_windows == 0))
    )
    print(
        "JAMMING pencereleri:",
        int(np.sum(y_windows == 1))
    )

    return (
        X_windows,
        y_windows,
        group_windows,
        fold_windows
    )


# --------------------------------------------------
# TEMPORAL CNN + BIGRU + ATTENTION EĞİTİMİ
# --------------------------------------------------

def train_temporal_model(
    X_train,
    y_train,
    input_features,
    fold
):

    print(
        f"\nFold {fold}: Temporal model eğitiliyor..."
    )

    model = TemporalResidualHybrid(
        input_features=input_features
    ).to(DEVICE)

    classifier = nn.Linear(
        32,
        1
    ).to(DEVICE)

    X_tensor = torch.tensor(
        X_train,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_train,
        dtype=torch.float32
    ).unsqueeze(1)

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    positive_count = max(
        int(np.sum(y_train == 1)),
        1
    )

    negative_count = int(
        np.sum(y_train == 0)
    )

    pos_weight = torch.tensor(
        [negative_count / positive_count],
        dtype=torch.float32
    )

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.AdamW(
        list(model.parameters())
        + list(classifier.parameters()),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    for epoch in range(EPOCHS):

        model.train()
        classifier.train()

        total_loss = 0.0

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            representations = model(batch_X)

            logits = classifier(
                representations
            )

            loss = criterion(
                logits,
                batch_y
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = (
            total_loss / max(len(loader), 1)
        )

        print(
            f"Fold {fold} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.5f}"
        )

    # Eğitim tamamlandıktan sonra yalnızca
    # özellik çıkarımı için model kullanılacak.
    model.eval()

    classifier.eval()

    return model


# --------------------------------------------------
# 32 BOYUTLU ÖZELLİKLERİ ÇIKAR
# --------------------------------------------------

def extract_representations(
    model,
    X
):

    model.eval()

    tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    representations = []

    with torch.no_grad():

        for start in range(
            0,
            len(tensor),
            BATCH_SIZE
        ):

            batch = tensor[
                start:start + BATCH_SIZE
            ].to(DEVICE)

            output = model(batch)

            representations.append(
                output.cpu().numpy()
            )

    return np.concatenate(
        representations,
        axis=0
    )


# --------------------------------------------------
# ANA EĞİTİM SÜRECİ
# --------------------------------------------------

def main():

    set_seed(RANDOM_STATE)

    print("=" * 60)
    print("TEMPORAL RESIDUAL-HYBRID EĞİTİMİ")
    print("=" * 60)

    # 1. Veri setini yükle.
    X, y, groups, folds = load_dataset()

    X = X.drop(columns=RAWX_EXCLUDED_FEATURES)

    print("\nRAWX ?zellik ??karma deneyi")
    print("??kar?lan ?zellikler:", RAWX_EXCLUDED_FEATURES)
    print("Kalan orijinal ?zellik say?s?:", X.shape[1])

    # 2. Zaman damgalarını oku.
    timestamp_df = pd.read_csv(
        DATA_PATH,
        usecols=["rawx_timestamp"],
        dtype=str,
        encoding="utf-8-sig"
    )

    timestamps = pd.to_datetime(
        timestamp_df["rawx_timestamp"],
        errors="coerce"
    )

    if timestamps.isna().any():
        raise ValueError(
            "RAWX timestamp içinde eksik değer var."
        )

    # 3. Fold bilgilerini doğrula.
    unique_folds = sorted(
        folds.unique()
    )

    if unique_folds != [1, 2, 3, 4]:
        raise ValueError(
            f"Beklenmeyen fold değerleri: {unique_folds}"
        )

    # Her event_group yalnızca tek fold'da olmalı.
    group_fold_counts = pd.DataFrame({
        "group": groups,
        "fold": folds
    }).groupby("group")["fold"].nunique()

    if (group_fold_counts > 1).any():
        raise ValueError(
            "Bir event_group birden fazla fold içinde!"
        )

    # 4. Her dış fold için ayrı deney.
    all_results = []
    all_predictions = []

    for fold in unique_folds:

        print("\n" + "=" * 60)
        print(f"OUTER FOLD {fold}")
        print("=" * 60)

        train_row_indices = np.where(
            folds.to_numpy() != fold
        )[0]

        test_row_indices = np.where(
            folds.to_numpy() == fold
        )[0]

        # Kalman parametreleri sadece eğitim verisiyle fit edilir.
        kalman_features = create_kalman_features(
            X,
            groups,
            train_row_indices,
            timestamps
        )

        # Ölçekleme ve eksik değer doldurma
        # yalnızca eğitim satırlarından öğrenilir.
        features = prepare_features(
            X,
            kalman_features,
            train_row_indices
        )

        # Zamansal pencereleri oluştur.
        (
            X_windows,
            y_windows,
            window_groups,
            window_folds
        ) = create_windows(
            features,
            y,
            groups,
            folds,
            timestamps
        )

        train_mask = (
            window_folds != fold
        )

        test_mask = (
            window_folds == fold
        )

        X_train = X_windows[train_mask]
        y_train = y_windows[train_mask]

        X_test = X_windows[test_mask]
        y_test = y_windows[test_mask]

        train_groups = window_groups[train_mask]
        test_groups = window_groups[test_mask]

        # Grup kesişimi olmamalı.
        overlap = set(train_groups).intersection(
            set(test_groups)
        )

        if overlap:
            raise ValueError(
                f"Train-test grup sızıntısı: {overlap}"
            )

        print("\nTrain pencere sayısı:", len(X_train))
        print("Test pencere sayısı:", len(X_test))

        print(
            "Train sınıf dağılımı:",
            np.bincount(y_train, minlength=2)
        )

        print(
            "Test sınıf dağılımı:",
            np.bincount(y_test, minlength=2)
        )

        if len(np.unique(y_train)) < 2:
            raise ValueError(
                "Eğitim fold'unda iki sınıf da bulunmalı."
            )

        if len(np.unique(y_test)) < 2:
            raise ValueError(
                "Test fold'unda iki sınıf da bulunmalı."
            )

        # Gerçek giriş boyutu:
        # 61 orijinal + 8 Kalman = 69
        input_features = X_train.shape[2]

        # 5. Temporal CNN + BiGRU + Attention eğitimi.
        temporal_model = train_temporal_model(
            X_train,
            y_train,
            input_features,
            fold
        )

        # 6. 32 boyutlu temsil çıkar.
        train_representations = extract_representations(
            temporal_model,
            X_train
        )

        test_representations = extract_representations(
            temporal_model,
            X_test
        )

        print(
            "\nTemsil boyutu:",
            train_representations.shape
        )

        # 7. LightGBM eğitimi.
        print("\nLightGBM eğitiliyor...")

        lightgbm = LightGBMHead()

        lightgbm.fit(
            train_representations,
            y_train
        )

        probabilities = lightgbm.predict_proba(
            test_representations
        )[:, 1]

        predictions = (
            probabilities >= 0.5
        ).astype(int)

        # 8. Performans ölçümleri.
        accuracy = accuracy_score(
            y_test,
            predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_test,
            predictions
        )

        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        roc_auc = roc_auc_score(
            y_test,
            probabilities
        )

        pr_auc = average_precision_score(
            y_test,
            probabilities
        )

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        print("\nFOLD SONUÇLARI")
        print("-" * 40)

        print("Accuracy:", round(accuracy, 4))
        print(
            "Balanced Accuracy:",
            round(balanced_accuracy, 4)
        )
        print("Precision:", round(precision, 4))
        print("Recall:", round(recall, 4))
        print("F1:", round(f1, 4))
        print("ROC-AUC:", round(roc_auc, 4))
        print("PR-AUC:", round(pr_auc, 4))

        print("\nConfusion Matrix:")
        print(cm)

        # 9. Fold sonuçlarını kaydet.
        result = {
            "fold": fold,
            "train_windows": len(X_train),
            "test_windows": len(X_test),
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "tn": int(cm[0, 0]),
            "fp": int(cm[0, 1]),
            "fn": int(cm[1, 0]),
            "tp": int(cm[1, 1])
        }

        all_results.append(result)

        fold_predictions = pd.DataFrame({
            "fold": fold,
            "event_group": test_groups,
            "y_true": y_test,
            "y_probability": probabilities,
            "y_predicted": predictions
        })

        all_predictions.append(
            fold_predictions
        )

        # 10. Model ağırlıklarını kaydet.
        torch.save(
            temporal_model.state_dict(),
            RESULTS_DIR / f"temporal_model_fold_{fold}.pth"
        )

        print(
            f"\nFold {fold} tamamlandı."
        )

    # --------------------------------------------------
    # TÜM FOLD SONUÇLARI
    # --------------------------------------------------

    results_df = pd.DataFrame(
        all_results
    )

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    results_path = (
        RESULTS_DIR
        / "temporal_residual_results.csv"
    )

    predictions_path = (
        RESULTS_DIR
        / "temporal_residual_predictions.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
        encoding="utf-8-sig"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 60)
    print("DÖRT FOLD TAMAMLANDI")
    print("=" * 60)

    print("\nFold sonuçları:")
    print(results_df.to_string(index=False))

    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc"
    ]

    print("\nFold ortalamaları:")
    print(
        results_df[metric_columns].mean()
    )

    print("\nKaydedilen dosyalar:")
    print(results_path)
    print(predictions_path)

    print("\nEğitim süreci tamamlandı.")


# --------------------------------------------------
# PROGRAM BAŞLANGICI
# --------------------------------------------------

if __name__ == "__main__":

    main()
