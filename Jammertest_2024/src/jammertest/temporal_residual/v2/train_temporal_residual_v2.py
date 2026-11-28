from pathlib import Path
import json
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
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import label_binarize

import joblib

from src.jammertest.common import data_loader as common_data_loader
from src.jammertest.temporal_residual.v2.kalman_residual import (
    KalmanResidualFeatures
)
from src.jammertest.temporal_residual.v2.temporal_model import (
    TemporalResidualHybrid
)
from src.jammertest.temporal_residual.v2.lightgbm_head import (
    LightGBMHead
)


# --------------------------------------------------
# AYARLAR
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
common_data_loader.GROUP_B_FILE = BASE_DIR.parents[4] / "data" / "processed" / "model_ready" / "group_B_14_features.csv"

RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

WINDOW_SIZE = 5
STRIDE = 2
MAX_GAP_SECONDS = 2.0

EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

CLASS_NAMES = [
    "JAMMING",
    "SPOOFING",
    "JAMMING+SPOOFING"
]

N_CLASSES = 3
EXPECTED_INPUT_FEATURES = 42


# --------------------------------------------------
# TEKRARLANABILIRLIK
# --------------------------------------------------

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    torch.set_num_threads(2)


# --------------------------------------------------
# KALMAN OZELLIKLERI
# --------------------------------------------------

def create_kalman_features(
    X,
    groups,
    timestamps,
    source_indices,
    train_row_indices
):

    print("\nKalman özellikleri oluşturuluyor...")

    kalman = KalmanResidualFeatures()

    kalman.fit(X[train_row_indices])

    result = kalman.transform(
        X,
        groups,
        timestamps,
        source_indices
    )

    features = result.to_numpy(dtype=np.float32)

    if features.shape != (len(X), 28):
        raise ValueError(
            f"Beklenen Kalman boyutu (N,28), bulunan: {features.shape}"
        )

    if not np.isfinite(features).all():
        raise ValueError("Kalman çıktısında NaN veya Inf bulundu.")

    print("Kalman özellikleri:", features.shape)

    return features


# --------------------------------------------------
# OZELLIK HAZIRLAMA
# --------------------------------------------------

def prepare_features(
    X,
    kalman_features,
    train_row_indices
):

    original = np.asarray(X, dtype=float).copy()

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

    original[missing_rows, missing_cols] = medians[missing_cols]

    combined = np.concatenate(
        [original, kalman_features],
        axis=1
    )

    scaler = StandardScaler()

    scaler.fit(combined[train_row_indices])

    combined = scaler.transform(combined).astype(np.float32)

    if combined.shape[1] != EXPECTED_INPUT_FEATURES:
        raise ValueError(
            f"Beklenen 42 özellik, bulunan {combined.shape[1]}"
        )

    if not np.isfinite(combined).all():
        raise ValueError("Hazırlanan özelliklerde NaN veya Inf var.")

    return combined, scaler


# --------------------------------------------------
# ZAMANSAL PENCERELER
# --------------------------------------------------

def create_windows(
    features,
    y,
    groups,
    folds,
    timestamps,
    source_indices
):

    print("\nZamansal pencereler oluşturuluyor...")

    windows = []
    labels = []
    window_groups = []
    window_folds = []
    window_times = []
    window_source_indices = []

    gap_split_count = 0
    short_segment_count = 0

    for scenario in pd.unique(groups):

        indices = np.flatnonzero(groups == scenario)

        order_table = pd.DataFrame({
            "index": indices,
            "timestamp": timestamps[indices],
            "source_index": source_indices[indices]
        })

        order_table = order_table.sort_values(
            ["timestamp", "source_index"],
            kind="stable"
        )

        ordered_indices = order_table["index"].to_numpy()

        scenario_y = np.unique(y[ordered_indices])
        scenario_folds = np.unique(folds[ordered_indices])

        if len(scenario_y) != 1:
            raise ValueError(
                f"{scenario}: birden fazla sınıf bulundu."
            )

        if len(scenario_folds) != 1:
            raise ValueError(
                f"{scenario}: birden fazla LOSO fold bulundu."
            )

        ordered_times = timestamps[ordered_indices]

        gaps = (
            pd.Series(ordered_times)
            .diff()
            .dt.total_seconds()
            .to_numpy()
        )

        segment_start = 0

        for position in range(1, len(ordered_indices) + 1):

            boundary = position == len(ordered_indices)

            if not boundary:
                boundary = gaps[position] > MAX_GAP_SECONDS

            if not boundary:
                continue

            segment_end = position
            segment_length = segment_end - segment_start

            if segment_length >= WINDOW_SIZE:

                for start in range(
                    segment_start,
                    segment_end - WINDOW_SIZE + 1,
                    STRIDE
                ):

                    window_indices = ordered_indices[
                        start:start + WINDOW_SIZE
                    ]

                    windows.append(features[window_indices])

                    labels.append(int(y[window_indices[0]]))

                    window_groups.append(scenario)

                    window_folds.append(
                        int(folds[window_indices[0]])
                    )

                    window_times.append(
                        ordered_times.iloc[start].isoformat()
                    )

                    window_source_indices.append(
                        source_indices[window_indices].tolist()
                    )

            else:
                short_segment_count += 1

            if position < len(ordered_indices):
                gap_split_count += 1

            segment_start = position

    X_windows = np.asarray(windows, dtype=np.float32)
    y_windows = np.asarray(labels, dtype=np.int64)
    groups_windows = np.asarray(window_groups)
    folds_windows = np.asarray(window_folds, dtype=np.int64)

    if len(X_windows) == 0:
        raise ValueError("Hiç pencere oluşturulamadı.")

    if X_windows.shape[1:] != (
        WINDOW_SIZE,
        EXPECTED_INPUT_FEATURES
    ):
        raise ValueError(
            f"Beklenmeyen pencere boyutu: {X_windows.shape}"
        )

    if not np.isfinite(X_windows).all():
        raise ValueError("Pencerelerde NaN veya Inf bulundu.")

    print("Pencere boyutu:", X_windows.shape)
    print("Senaryo sayısı:", len(np.unique(groups_windows)))
    print("Fold sayısı:", len(np.unique(folds_windows)))
    print("Zaman boşluğu bölünmesi:", gap_split_count)
    print("Kısa segment:", short_segment_count)

    print("\nPencere sınıf dağılımı:")

    for class_id, count in zip(
        *np.unique(y_windows, return_counts=True)
    ):
        print(f"{CLASS_NAMES[class_id]}: {count}")

    return (
        X_windows,
        y_windows,
        groups_windows,
        folds_windows,
        np.asarray(window_times),
        np.asarray(window_source_indices, dtype=object)
    )


# --------------------------------------------------
# TEMPORAL MODEL EGITIMI
# --------------------------------------------------

def train_temporal_model(
    X_train,
    y_train,
    fold
):

    print(f"\nFold {fold}: Temporal CNN-BiGRU eğitiliyor...")

    model = TemporalResidualHybrid(
        input_features=EXPECTED_INPUT_FEATURES
    ).to(DEVICE)

    classifier = nn.Linear(
        32,
        N_CLASSES
    ).to(DEVICE)

    X_tensor = torch.tensor(
        X_train,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_train,
        dtype=torch.long
    )

    dataset = TensorDataset(
        X_tensor,
        y_tensor
    )

    generator = torch.Generator()
    generator.manual_seed(RANDOM_STATE + fold)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    counts = np.bincount(
        y_train,
        minlength=N_CLASSES
    )

    if np.any(counts == 0):
        raise ValueError(
            f"Fold {fold}: eğitimde eksik sınıf {counts}"
        )

    class_weights = len(y_train) / (
        N_CLASSES * counts
    )

    class_weights = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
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

            logits = classifier(representations)

            loss = criterion(logits, batch_y)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        average_loss = total_loss / max(len(loader), 1)

        print(
            f"Fold {fold} | "
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {average_loss:.5f}"
        )

    model.eval()
    classifier.eval()

    return model, classifier


# --------------------------------------------------
# TEMSIL CIKARIMI
# --------------------------------------------------

def extract_representations(model, X):

    model.eval()

    tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    representations = []

    with torch.no_grad():

        for start in range(0, len(tensor), BATCH_SIZE):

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
# ANA EGITIM
# --------------------------------------------------

def main():

    set_seed(RANDOM_STATE)

    print("=" * 65)
    print("TEMPORAL RESIDUAL-HYBRID V2 - JAMMERTEST")
    print("=" * 65)

    data = common_data_loader.load_dataset(feature_group="B")

    X = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.int64)
    groups = np.asarray(data["groups"]).astype(str)
    folds = np.asarray(data["folds"], dtype=np.int64)

    metadata = data["metadata"].reset_index(drop=True)

    timestamps = pd.to_datetime(
        metadata["real_time"],
        errors="coerce"
    )

    source_indices = metadata[
        "source_record_index"
    ].to_numpy()

    if timestamps.isna().any():
        raise ValueError("Geçersiz zaman damgası bulundu.")

    if X.shape[1] != 14:
        raise ValueError(f"Group B 14 özellik olmalı: {X.shape}")

    if set(np.unique(y)) != {0, 1, 2}:
        raise ValueError("Üç sınıfın tamamı bulunmalıdır.")

    unique_folds = sorted(np.unique(folds).tolist())

    if unique_folds != list(range(1, 19)):
        raise ValueError(
            f"18 LOSO fold bekleniyordu: {unique_folds}"
        )

    if len(np.unique(groups)) != 18:
        raise ValueError("18 senaryo bekleniyordu.")

    print("\nHam veri:", X.shape)
    print("Senaryo:", len(np.unique(groups)))
    print("LOSO fold:", len(unique_folds))

    # Tüm dış fold'larda ortak pencere yapısı.
    # Özellik dönüşümleri her dış fold içinde ayrı fit edilir.
    all_predictions = []
    fold_summaries = []
    all_feature_importances = []

    for fold in unique_folds:

        print("\n" + "=" * 65)
        print(f"OUTER LOSO FOLD {fold}/18")
        print("=" * 65)

        train_row_indices = np.flatnonzero(folds != fold)
        test_row_indices = np.flatnonzero(folds == fold)

        train_scenarios = set(groups[train_row_indices])
        test_scenarios = set(groups[test_row_indices])

        if train_scenarios.intersection(test_scenarios):
            raise ValueError("Train-test senaryo sızıntısı bulundu.")

        print("Eğitim senaryosu:", len(train_scenarios))
        print("Test senaryosu:", len(test_scenarios))

        # Kalman yalnızca dış eğitim verisiyle fit edilir.
        kalman_features = create_kalman_features(
            X,
            groups,
            timestamps,
            source_indices,
            train_row_indices
        )

        # Ölçekleme yalnızca dış eğitim verisiyle fit edilir.
        features, scaler = prepare_features(
            X,
            kalman_features,
            train_row_indices
        )

        # Aynı zaman penceresi kuralları bütün senaryolara uygulanır.
        (
            X_windows,
            y_windows,
            window_groups,
            window_folds,
            window_times,
            window_source_indices
        ) = create_windows(
            features,
            y,
            groups,
            folds,
            timestamps,
            source_indices
        )

        train_mask = window_folds != fold
        test_mask = window_folds == fold

        X_train = X_windows[train_mask]
        y_train = y_windows[train_mask]

        X_test = X_windows[test_mask]
        y_test = y_windows[test_mask]

        train_groups = window_groups[train_mask]
        test_groups = window_groups[test_mask]

        if set(train_groups).intersection(set(test_groups)):
            raise ValueError("Pencere seviyesinde grup sızıntısı bulundu.")

        if len(np.unique(y_train)) != 3:
            raise ValueError("Eğitim pencerelerinde üç sınıf bulunmalıdır.")

        if len(np.unique(y_test)) != 1:
            raise ValueError("LOSO test fold'u tek senaryo/sınıf olmalıdır.")

        print("\nEğitim pencereleri:", len(X_train))
        print("Test pencereleri:", len(X_test))
        print(
            "Eğitim sınıf dağılımı:",
            np.bincount(y_train, minlength=3)
        )
        print(
            "Test sınıf dağılımı:",
            np.bincount(y_test, minlength=3)
        )

        # Temporal model.
        temporal_model, neural_classifier = train_temporal_model(
            X_train,
            y_train,
            fold
        )

        # 32 boyutlu temsiller.
        train_representations = extract_representations(
            temporal_model,
            X_train
        )

        test_representations = extract_representations(
            temporal_model,
            X_test
        )

        if train_representations.shape[1] != 32:
            raise ValueError("Temsil boyutu 32 olmalıdır.")

        # LightGBM üç sınıflı sınıflandırıcı.
        print("\nLightGBM eğitiliyor...")

        lightgbm = LightGBMHead(
            random_state=RANDOM_STATE + fold
        )

        lightgbm.fit(
            train_representations,
            y_train
        )

        probabilities = lightgbm.predict_proba(
            test_representations
        )

        model_classes = lightgbm.model.classes_

        aligned_probabilities = np.zeros(
            (len(X_test), N_CLASSES),
            dtype=float
        )

        for column, class_id in enumerate(model_classes):
            aligned_probabilities[:, int(class_id)] = (
                probabilities[:, column]
            )

        predictions = np.argmax(
            aligned_probabilities,
            axis=1
        )

        if not np.isfinite(aligned_probabilities).all():
            raise ValueError("Tahmin olasılıklarında NaN/Inf bulundu.")

        if not np.allclose(
            aligned_probabilities.sum(axis=1),
            1.0,
            atol=1e-5
        ):
            raise ValueError("Tahmin olasılıkları toplamı 1 değil.")

        fold_predictions = pd.DataFrame({
            "fold": fold,
            "scenario": test_groups,
            "window_start_time": window_times[test_mask],
            "y_true": y_test,
            "y_predicted": predictions,
            "prob_jamming": aligned_probabilities[:, 0],
            "prob_spoofing": aligned_probabilities[:, 1],
            "prob_jamming_spoofing": aligned_probabilities[:, 2]
        })

        all_predictions.append(fold_predictions)

        feature_importance = lightgbm.get_feature_importance()

        all_feature_importances.append(
            pd.DataFrame({
                "fold": fold,
                "representation_feature": np.arange(
                    len(feature_importance)
                ),
                "importance": feature_importance
            })
        )

        torch.save(
            {
                "temporal_model": temporal_model.state_dict(),
                "neural_classifier": neural_classifier.state_dict(),
                "fold": fold,
                "input_features": EXPECTED_INPUT_FEATURES
            },
            RESULTS_DIR / f"temporal_residual_v2_jammertest_fold_{fold}.pth"
        )

        joblib.dump(
            lightgbm.model,
            RESULTS_DIR / f"temporal_residual_lightgbm_fold_{fold}.joblib"
        )

        joblib.dump(
            scaler,
            RESULTS_DIR / f"temporal_residual_scaler_fold_{fold}.joblib"
        )

        fold_summaries.append({
            "fold": fold,
            "train_windows": len(X_train),
            "test_windows": len(X_test),
            "test_scenario": str(test_groups[0]),
            "test_class": int(y_test[0])
        })

        print(f"\nFold {fold} tamamlandı.")

    # --------------------------------------------------
    # TOPLU OOF DEGERLENDIRME
    # --------------------------------------------------

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    if len(predictions_df) != sum(
        item["test_windows"] for item in fold_summaries
    ):
        raise ValueError("OOF tahmin sayısı tutarsız.")

    y_true = predictions_df["y_true"].to_numpy(dtype=int)

    y_pred = predictions_df["y_predicted"].to_numpy(dtype=int)

    probability_matrix = predictions_df[
        [
            "prob_jamming",
            "prob_spoofing",
            "prob_jamming_spoofing"
        ]
    ].to_numpy()

    accuracy = accuracy_score(y_true, y_pred)

    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)

    macro_precision = precision_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        average="weighted",
        zero_division=0
    )

    macro_roc_auc = roc_auc_score(
        y_true,
        probability_matrix,
        multi_class="ovr",
        average="macro",
        labels=[0, 1, 2]
    )

    y_true_binary = label_binarize(
        y_true,
        classes=[0, 1, 2]
    )

    macro_average_precision = average_precision_score(
        y_true_binary,
        probability_matrix,
        average="macro"
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1, 2]
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=CLASS_NAMES,
        zero_division=0
    )

    metrics = {
        "dataset": "Jammertest 2024 MON-RF",
        "feature_group": "Group B",
        "model": "TemporalResidual-Hybrid V2",
        "window_size": WINDOW_SIZE,
        "stride": STRIDE,
        "max_gap_seconds": MAX_GAP_SECONDS,
        "input_features": EXPECTED_INPUT_FEATURES,
        "scenario_count": 18,
        "loso_folds": 18,
        "oof_windows": len(y_true),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "macro_roc_auc_ovr": float(macro_roc_auc),
        "macro_average_precision": float(macro_average_precision),
        "confusion_matrix": cm.tolist()
    }

    predictions_path = (
        RESULTS_DIR / "temporal_residual_v2_jammertest_oof_predictions.csv"
    )

    metrics_path = (
        RESULTS_DIR / "temporal_residual_v2_jammertest_metrics.json"
    )

    summary_path = (
        RESULTS_DIR / "temporal_residual_v2_jammertest_summary.txt"
    )

    fold_path = (
        RESULTS_DIR / "temporal_residual_v2_jammertest_fold_summary.csv"
    )

    importance_path = (
        RESULTS_DIR / "temporal_residual_v2_jammertest_feature_importance.csv"
    )

    predictions_df.to_csv(
        predictions_path,
        index=False,
        encoding="utf-8-sig"
    )

    with open(metrics_path, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4, ensure_ascii=False)

    pd.DataFrame(fold_summaries).to_csv(
        fold_path,
        index=False,
        encoding="utf-8-sig"
    )

    pd.concat(
        all_feature_importances,
        ignore_index=True
    ).to_csv(
        importance_path,
        index=False,
        encoding="utf-8-sig"
    )

    summary = f"""
TEMPORAL RESIDUAL-HYBRID V2 + LIGHTGBM
JAMMERTEST 2024 - GROUP B
==================================================

Accuracy: {accuracy:.6f}
Balanced Accuracy: {balanced_accuracy:.6f}
Macro Precision: {macro_precision:.6f}
Macro Recall: {macro_recall:.6f}
Macro F1: {macro_f1:.6f}
Weighted F1: {weighted_f1:.6f}
Macro ROC-AUC OVR: {macro_roc_auc:.6f}
Macro Average Precision: {macro_average_precision:.6f}

OOF window count: {len(y_true)}
LOSO folds: 18
Input features: 42
Window size: {WINDOW_SIZE}
Stride: {STRIDE}
Maximum time gap: {MAX_GAP_SECONDS} seconds

CONFUSION MATRIX
{cm}

CLASSIFICATION REPORT
{report}

==================================================
TRAINING COMPLETED
"""

    with open(summary_path, "w", encoding="utf-8") as file:
        file.write(summary)

    print("\n" + "=" * 65)
    print("TEMPORAL RESIDUAL-HYBRID V2 + LIGHTGBM")
    print("=" * 65)

    print(f"Accuracy: {accuracy:.6f}")
    print(f"Balanced Accuracy: {balanced_accuracy:.6f}")
    print(f"Macro Precision: {macro_precision:.6f}")
    print(f"Macro Recall: {macro_recall:.6f}")
    print(f"Macro F1: {macro_f1:.6f}")
    print(f"Weighted F1: {weighted_f1:.6f}")
    print(f"Macro ROC-AUC: {macro_roc_auc:.6f}")
    print(f"Macro Average Precision: {macro_average_precision:.6f}")

    print("\nConfusion matrix:")
    print(cm)

    print("\nClassification report:")
    print(report)

    print("\nKaydedilen dosyalar:")
    print(predictions_path)
    print(metrics_path)
    print(summary_path)
    print(fold_path)
    print(importance_path)

    print("\nTEMPORAL RESIDUAL-HYBRID TAMAMLANDI.")


if __name__ == "__main__":
    main()




