import os
import json
import random
import hashlib
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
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
from xgboost import XGBClassifier

from trifuse_model import TriFuseCNNGRU


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

SEED = 42
EPOCHS = 30
BATCH_SIZE = 64
LEARNING_RATE = 0.001
INNER_FOLDS = 3
REPEATS = 3

DEVICE = torch.device("cpu")

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "trifuse_windows_5s_stride2_v2.npz"
OUTPUT_BASE = BASE_DIR / "results_protocol_v2"

CLASS_NAMES = {
    0: "SPOOFING",
    1: "JAMMING"
}


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. DATA LOADING AND VALIDATION
# ============================================================

def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    data = np.load(path, allow_pickle=False)

    required_keys = [
        "X",
        "y",
        "groups",
        "folds",
        "timestamps",
        "feature_names",
        "window_size",
        "stride"
    ]

    missing = [key for key in required_keys if key not in data.files]

    if missing:
        raise ValueError(f"Missing NPZ keys: {missing}")

    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(str)
    folds = data["folds"].astype(np.int64)
    timestamps = data["timestamps"].astype(str)
    feature_names = data["feature_names"].astype(str)

    window_size = int(data["window_size"])
    stride = int(data["stride"])

    if X.ndim != 3:
        raise ValueError(f"X must be 3D, received {X.shape}")

    n_samples, time_steps, n_features = X.shape

    if len(y) != n_samples:
        raise ValueError("X/y sample count mismatch.")

    if len(groups) != n_samples or len(folds) != n_samples:
        raise ValueError("Group/fold sample count mismatch.")

    if len(timestamps) != n_samples:
        raise ValueError("Timestamp sample count mismatch.")

    if len(feature_names) != n_features:
        raise ValueError("Feature-name count mismatch.")

    if len(np.unique(feature_names)) != len(feature_names):
        raise ValueError("Duplicate feature names detected.")

    if set(np.unique(y)) != {0, 1}:
        raise ValueError(f"Expected binary labels 0/1, got {np.unique(y)}")

    if not np.isfinite(X[~np.isnan(X)]).all():
        raise ValueError("Infinite values detected in dataset.")

    if window_size != time_steps:
        raise ValueError("Window size metadata does not match X.")

    if stride <= 0:
        raise ValueError("Invalid stride metadata.")

    # Each event group must belong to exactly one fold and one class.
    group_frame = pd.DataFrame({
        "group": groups,
        "fold": folds,
        "label": y
    })

    if (group_frame.groupby("group")["fold"].nunique() > 1).any():
        raise ValueError("A group appears in multiple outer folds.")

    if (group_frame.groupby("group")["label"].nunique() > 1).any():
        raise ValueError("A group contains multiple labels.")

    print("\nDATASET VALIDATION")
    print("-" * 55)
    print("X shape:", X.shape)
    print("Labels:", dict(zip(*np.unique(y, return_counts=True))))
    print("Groups:", len(np.unique(groups)))
    print("Folds:", np.unique(folds))
    print("Features:", n_features)
    print("Window size:", window_size)
    print("Stride:", stride)
    print("NaN count:", int(np.isnan(X).sum()))
    print("Inf count:", int(np.isinf(X).sum()))
    print("Dataset validation passed.")

    return X, y, groups, folds, timestamps, feature_names


# ============================================================
# 4. PREPROCESSING
# ============================================================

def fit_preprocessor(X_train):
    # Imputer and scaler are fitted only on training data.
    imputer = SimpleImputer(
        strategy="median",
        keep_empty_features=True
    )

    scaler = StandardScaler()

    n_features = X_train.shape[2]

    train_2d = X_train.reshape(-1, n_features)

    train_imputed = imputer.fit_transform(train_2d)
    train_scaled = scaler.fit_transform(train_imputed)

    train_processed = train_scaled.reshape(
        X_train.shape
    ).astype(np.float32)

    return imputer, scaler, train_processed


def transform_data(X, imputer, scaler):
    n_samples, time_steps, n_features = X.shape

    X_2d = X.reshape(-1, n_features)
    X_imputed = imputer.transform(X_2d)
    X_scaled = scaler.transform(X_imputed)

    return X_scaled.reshape(
        n_samples,
        time_steps,
        n_features
    ).astype(np.float32)


# ============================================================
# 5. NEURAL NETWORK CLASSIFIER
# ============================================================

class TriFuseClassifier(nn.Module):

    def __init__(self, input_features):
        super().__init__()

        self.feature_extractor = TriFuseCNNGRU(
            input_features=input_features,
            cnn_channels=32,
            gru_hidden=32,
            fusion_dim=32,
            dropout=0.3
        )

        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(16, 2)
        )

    def forward(self, x):
        features = self.feature_extractor(x)
        return self.classifier(features)


# ============================================================
# 6. MODEL TRAINING
# ============================================================

def train_neural_model(
    X_train,
    y_train,
    seed
):
    set_seed(seed)

    if len(np.unique(y_train)) != 2:
        raise ValueError(
            "Training split must contain both classes."
        )

    X_tensor = torch.tensor(
        X_train,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y_train,
        dtype=torch.long
    )

    dataset = TensorDataset(X_tensor, y_tensor)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    model = TriFuseClassifier(
        input_features=X_train.shape[2]
    ).to(DEVICE)

    class_counts = np.bincount(y_train, minlength=2)

    weights = len(y_train) / (
        2.0 * np.maximum(class_counts, 1)
    )

    class_weights = torch.tensor(
        weights,
        dtype=torch.float32,
        device=DEVICE
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE
    )

    for epoch in range(EPOCHS):
        model.train()

        epoch_loss = 0.0

        for batch_X, batch_y in loader:
            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            epoch_loss += loss.item()

    return model


# ============================================================
# 7. PROBABILITY PREDICTION
# ============================================================

def predict_probabilities(model, X):
    model.eval()

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32,
        device=DEVICE
    )

    probabilities = []

    with torch.inference_mode():
        for start in range(0, len(X_tensor), BATCH_SIZE):
            batch = X_tensor[start:start + BATCH_SIZE]

            logits = model(batch)
            probs = torch.softmax(logits, dim=1)

            probabilities.append(
                probs[:, 1].cpu().numpy()
            )

    result = np.concatenate(probabilities)

    if not np.isfinite(result).all():
        raise ValueError("Non-finite neural probabilities.")

    if np.any((result < 0) | (result > 1)):
        raise ValueError("Invalid probability values.")

    return result


# ============================================================
# 8. METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):
    predictions = (
        probabilities >= 0.5
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_true, probabilities
        ),
        "average_precision": average_precision_score(
            y_true, probabilities
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp)
    }

    return metrics, predictions


# ============================================================
# 9. INNER CROSS-FITTING AND OUTER TEST ENSEMBLE
# ============================================================

def run_outer_fold(
    outer_fold,
    X,
    y,
    groups,
    folds,
    timestamps,
    feature_names,
    output_dir
):
    print("\n" + "=" * 65)
    print(f"OUTER FOLD {outer_fold}")
    print("=" * 65)

    test_mask = folds == outer_fold
    train_mask = folds != outer_fold

    X_train = X[train_mask]
    y_train = y[train_mask]
    groups_train = groups[train_mask]

    X_test = X[test_mask]
    y_test = y[test_mask]

    groups_test = groups[test_mask]
    timestamps_test = timestamps[test_mask]

    if len(np.unique(y_test)) != 2:
        raise ValueError(
            f"Outer fold {outer_fold} test set lacks a class."
        )

    if set(groups_train).intersection(set(groups_test)):
        raise ValueError(
            "Outer train/test group leakage detected."
        )

    if len(np.unique(y_train)) != 2:
        raise ValueError(
            "Outer training set lacks a class."
        )

    print("Train samples:", len(y_train))
    print("Test samples:", len(y_test))
    print("Train groups:", len(np.unique(groups_train)))
    print("Test groups:", len(np.unique(groups_test)))

    # Each training sample receives exactly one OOF prediction
    # per repeat.
    oof_probabilities = np.full(
        (len(y_train), REPEATS),
        np.nan,
        dtype=np.float64
    )

    # One full outer-training model per repeat predicts test data.
    test_probabilities = np.zeros(
        (len(y_test), REPEATS),
        dtype=np.float64
    )

    for repeat in range(REPEATS):

        print(
            f"\nRepeat {repeat + 1}/{REPEATS}"
        )

        inner_cv = StratifiedGroupKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=SEED + outer_fold * 100 + repeat
        )

        split_count = np.zeros(
            len(y_train),
            dtype=np.int64
        )

        for inner_fold, (inner_train_idx, inner_val_idx) in enumerate(
            inner_cv.split(
                X_train,
                y_train,
                groups_train
            ),
            start=1
        ):

            inner_train_groups = set(
                groups_train[inner_train_idx]
            )

            inner_val_groups = set(
                groups_train[inner_val_idx]
            )

            if inner_train_groups.intersection(inner_val_groups):
                raise ValueError(
                    "Inner group leakage detected."
                )

            y_inner_train = y_train[inner_train_idx]

            if len(np.unique(y_inner_train)) != 2:
                raise ValueError(
                    "Inner training split lacks a class."
                )

            # Fit preprocessing only on inner training data.
            imputer, scaler, X_inner_train = fit_preprocessor(
                X_train[inner_train_idx]
            )

            X_inner_val = transform_data(
                X_train[inner_val_idx],
                imputer,
                scaler
            )

            model_seed = (
                SEED
                + outer_fold * 1000
                + repeat * 100
                + inner_fold
            )

            model = train_neural_model(
                X_inner_train,
                y_inner_train,
                model_seed
            )

            val_probs = predict_probabilities(
                model,
                X_inner_val
            )

            oof_probabilities[
                inner_val_idx,
                repeat
            ] = val_probs

            split_count[inner_val_idx] += 1

            print(
                f"  Inner fold {inner_fold}: "
                f"train={len(inner_train_idx)}, "
                f"validation={len(inner_val_idx)}"
            )

            del model

        if not np.all(split_count == 1):
            raise ValueError(
                "Each sample must receive exactly one OOF "
                "prediction per repeat."
            )

        if np.isnan(oof_probabilities[:, repeat]).any():
            raise ValueError("OOF predictions contain NaN.")

        # Train a full outer-training model for this repeat.
        # Its preprocessing is fitted only on outer training data.
        imputer_full, scaler_full, X_full_train = fit_preprocessor(
            X_train
        )

        X_outer_test = transform_data(
            X_test,
            imputer_full,
            scaler_full
        )

        full_model_seed = (
            SEED
            + outer_fold * 1000
            + repeat * 100
            + 50
        )

        full_model = train_neural_model(
            X_full_train,
            y_train,
            full_model_seed
        )

        test_probabilities[:, repeat] = predict_probabilities(
            full_model,
            X_outer_test
        )

        print(
            "  Full outer-training model completed."
        )

        del full_model

    # Same number of predictions per sample in train and test.
    if oof_probabilities.shape[1] != test_probabilities.shape[1]:
        raise ValueError("OOF/test ensemble count mismatch.")

    oof_mean = oof_probabilities.mean(axis=1)
    test_mean = test_probabilities.mean(axis=1)

    # --------------------------------------------------------
    # XGBoost meta-classifier
    # --------------------------------------------------------

    class_counts = np.bincount(y_train, minlength=2)

    scale_pos_weight = (
        class_counts[0] / class_counts[1]
    )

    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        random_state=SEED + outer_fold,
        n_jobs=-1,
        verbosity=0
    )

    xgb_model.fit(
        oof_mean.reshape(-1, 1),
        y_train
    )

    hybrid_probs = xgb_model.predict_proba(
        test_mean.reshape(-1, 1)
    )[:, 1]

    neural_metrics, neural_predictions = calculate_metrics(
        y_test,
        test_mean
    )

    hybrid_metrics, hybrid_predictions = calculate_metrics(
        y_test,
        hybrid_probs
    )

    # --------------------------------------------------------
    # Save fold outputs
    # --------------------------------------------------------

    prediction_df = pd.DataFrame({
        "fold": outer_fold,
        "group": groups_test,
        "timestamp": timestamps_test,
        "true_label": y_test,
        "true_class": [
            CLASS_NAMES[int(label)] for label in y_test
        ],
        "neural_jamming_probability": test_mean,
        "hybrid_jamming_probability": hybrid_probs,
        "neural_prediction": neural_predictions,
        "hybrid_prediction": hybrid_predictions
    })

    prediction_path = (
        output_dir / f"predictions_fold_{outer_fold}.csv"
    )

    prediction_df.to_csv(
        prediction_path,
        index=False,
        encoding="utf-8-sig"
    )

    meta_df = pd.DataFrame({
        "group": groups_train,
        "true_label": y_train,
        "oof_probability_repeat_1": oof_probabilities[:, 0],
        "oof_probability_repeat_2": oof_probabilities[:, 1],
        "oof_probability_repeat_3": oof_probabilities[:, 2],
        "oof_probability_mean": oof_mean
    })

    meta_df.to_csv(
        output_dir / f"oof_meta_features_fold_{outer_fold}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    xgb_model.save_model(
        str(output_dir / f"xgboost_fold_{outer_fold}.json")
    )

    result = {
        "fold": outer_fold,
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "train_groups": len(np.unique(groups_train)),
        "test_groups": len(np.unique(groups_test))
    }

    for key, value in neural_metrics.items():
        result[f"neural_{key}"] = value

    for key, value in hybrid_metrics.items():
        result[f"hybrid_{key}"] = value

    print("\nNEURAL MODEL")
    for key, value in neural_metrics.items():
        print(f"{key}: {value}")

    print("\nHYBRID MODEL")
    for key, value in hybrid_metrics.items():
        print(f"{key}: {value}")

    return result, prediction_df


# ============================================================
# 10. OUTPUT DIRECTORY
# ============================================================

def create_run_directory():
    OUTPUT_BASE.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_dir = OUTPUT_BASE / f"run_{timestamp}"

    counter = 1

    while run_dir.exists():
        run_dir = OUTPUT_BASE / f"run_{timestamp}_{counter}"
        counter += 1

    run_dir.mkdir(parents=True)

    return run_dir


# ============================================================
# 11. MAIN
# ============================================================

def main():
    set_seed(SEED)

    print("=" * 65)
    print("TRIFUSE CNN-GRU HYBRID - PROTOCOL V2")
    print("=" * 65)

    X, y, groups, folds, timestamps, feature_names = (
        load_dataset(DATA_PATH)
    )

    run_dir = create_run_directory()

    dataset_hash = hashlib.sha256(
        DATA_PATH.read_bytes()
    ).hexdigest()

    config = {
        "experiment": "TriFuse CNN-GRU Hybrid Protocol V2",
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "inner_folds": INNER_FOLDS,
        "repeats": REPEATS,
        "device": str(DEVICE),
        "dataset": str(DATA_PATH.name),
        "dataset_sha256": dataset_hash,
        "samples": int(len(y)),
        "features": int(X.shape[2]),
        "window_size": int(X.shape[1]),
        "feature_names": feature_names.tolist(),
        "class_mapping": {
            str(key): value
            for key, value in CLASS_NAMES.items()
        },
        "outer_folds": np.unique(folds).tolist(),
        "created_at": datetime.now().isoformat()
    }

    with open(
        run_dir / "run_config.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            config,
            file,
            indent=4,
            ensure_ascii=False
        )

    all_results = []
    all_predictions = []

    for outer_fold in sorted(np.unique(folds)):
        result, predictions = run_outer_fold(
            int(outer_fold),
            X,
            y,
            groups,
            folds,
            timestamps,
            feature_names,
            run_dir
        )

        all_results.append(result)
        all_predictions.append(predictions)

        pd.DataFrame(all_results).to_csv(
            run_dir / "trifuse_results.csv",
            index=False,
            encoding="utf-8-sig"
        )

    results_df = pd.DataFrame(all_results)

    predictions_df = pd.concat(
        all_predictions,
        ignore_index=True
    )

    results_df.to_csv(
        run_dir / "trifuse_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    predictions_df.to_csv(
        run_dir / "all_outer_fold_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)

    print("\nResults directory:")
    print(run_dir)

    print("\nFold metrics:")
    print(results_df.to_string(index=False))

    print("\nMean metrics:")
    numeric_columns = results_df.select_dtypes(
        include=[np.number]
    ).columns

    print(
        results_df[numeric_columns]
        .mean()
        .to_string()
    )


if __name__ == "__main__":
    main()
