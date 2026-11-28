import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier

from src.jammertest.trifuse.v1.trifuse_model import TriFuseCNNGRU


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.001
INNER_FOLDS = 3

DEVICE = torch.device("cpu")

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "trifuse_jammertest_group_B_windows_5s_stride2.npz"
)

OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = [
    "JAMMING",
    "SPOOFING",
    "JAMMING+SPOOFING"
]

N_CLASSES = 3


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


set_seed(SEED)
torch.set_num_threads(2)


# ============================================================
# 3. LOAD JAMMERTEST WINDOWS
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Window dataset not found: {DATA_PATH}"
    )

data = np.load(DATA_PATH, allow_pickle=False)

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)
groups = data["groups"].astype(str)
folds = data["folds"].astype(np.int64)

feature_names = data["feature_names"].astype(str)
stored_class_names = data["class_names"].astype(str).tolist()

FEATURE_COUNT = X.shape[2]
TIME_STEPS = X.shape[1]

if stored_class_names != CLASS_NAMES:
    raise ValueError(
        f"Unexpected class order: {stored_class_names}"
    )

if X.shape[1:] != (5, 14):
    raise ValueError(
        f"Expected window shape (N, 5, 14), got {X.shape}"
    )

if not np.isfinite(X).all():
    raise ValueError("Input contains NaN or infinite values.")

if set(np.unique(y)) != {0, 1, 2}:
    raise ValueError("All three classes must be present.")

if len(np.unique(groups)) != 18:
    raise ValueError("Expected exactly 18 scenarios.")

if len(np.unique(folds)) != 18:
    raise ValueError("Expected exactly 18 LOSO folds.")

print("=" * 65)
print("JAMMERTEST TRIFUSE CNN-GRU TRAINING")
print("=" * 65)
print("X shape:", X.shape)
print("Feature count:", FEATURE_COUNT)
print("Time steps:", TIME_STEPS)
print("Scenario count:", len(np.unique(groups)))
print("LOSO fold count:", len(np.unique(folds)))
print("Device:", DEVICE)

print("\nClass distribution:")
for class_id, class_name in enumerate(CLASS_NAMES):
    print(f"{class_name}: {np.sum(y == class_id)}")


# ============================================================
# 4. TRIFUSE CLASSIFIER
# ============================================================

class TriFuseClassifier(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = TriFuseCNNGRU(
            input_features=FEATURE_COUNT,
            cnn_channels=32,
            gru_hidden=32,
            fusion_dim=32,
            dropout=0.3
        )

        self.classifier = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(16, N_CLASSES)
        )

    def get_representation(self, x):
        return self.encoder(x)

    def forward(self, x):
        representation = self.get_representation(x)
        return self.classifier(representation)


# ============================================================
# 5. TRAIN-ONLY PREPROCESSING
# ============================================================

def preprocess_data(X_train, X_other):

    n_features = X_train.shape[2]

    train_2d = X_train.reshape(-1, n_features)
    other_2d = X_other.reshape(-1, n_features)

    imputer = SimpleImputer(strategy="median")

    train_imputed = imputer.fit_transform(train_2d)
    other_imputed = imputer.transform(other_2d)

    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(train_imputed)
    other_scaled = scaler.transform(other_imputed)

    train_scaled = train_scaled.reshape(
        -1, TIME_STEPS, n_features
    ).astype(np.float32)

    other_scaled = other_scaled.reshape(
        -1, TIME_STEPS, n_features
    ).astype(np.float32)

    return train_scaled, other_scaled


# ============================================================
# 6. NEURAL MODEL TRAINING
# ============================================================

def train_neural_model(X_train, y_train, seed):

    set_seed(seed)

    dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    class_counts = np.bincount(
        y_train,
        minlength=N_CLASSES
    )

    if np.any(class_counts == 0):
        raise ValueError(
            f"A training class is missing: {class_counts}"
        )

    class_weights = (
        len(y_train) /
        (N_CLASSES * class_counts.astype(np.float64))
    )

    weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32
    ).to(DEVICE)

    model = TriFuseClassifier().to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=weights_tensor
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    for epoch in range(EPOCHS):

        model.train()
        total_loss = 0.0

        for batch_X, batch_y in loader:

            batch_X = batch_X.to(DEVICE)
            batch_y = batch_y.to(DEVICE)

            optimizer.zero_grad()

            logits = model(batch_X)
            loss = criterion(logits, batch_y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            total_loss += loss.item()

        if (
            epoch == 0
            or (epoch + 1) % 5 == 0
            or epoch == EPOCHS - 1
        ):
            average_loss = total_loss / len(loader)

            print(
                f"    Epoch {epoch + 1:02d}/{EPOCHS} "
                f"| Loss: {average_loss:.4f}"
            )

    return model


# ============================================================
# 7. EXTRACT REPRESENTATIONS AND PROBABILITIES
# ============================================================

def extract_outputs(model, X_data):

    dataset = TensorDataset(
        torch.tensor(X_data, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    representations = []
    probabilities = []

    model.eval()

    with torch.no_grad():

        for (batch_X,) in loader:

            batch_X = batch_X.to(DEVICE)

            representation = model.get_representation(batch_X)
            logits = model.classifier(representation)

            probs = torch.softmax(logits, dim=1)

            representations.append(
                representation.cpu().numpy()
            )

            probabilities.append(
                probs.cpu().numpy()
            )

    return (
        np.concatenate(representations, axis=0),
        np.concatenate(probabilities, axis=0)
    )


# ============================================================
# 8. MULTICLASS METRICS
# ============================================================

def calculate_metrics(y_true, probabilities):

    predictions = np.argmax(probabilities, axis=1)

    metrics = {
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "macro_precision": precision_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),
        "macro_recall": recall_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),
        "macro_f1": f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true,
            predictions,
            average="weighted",
            zero_division=0
        )
    }

    try:
        metrics["macro_roc_auc_ovr"] = roc_auc_score(
            y_true,
            probabilities,
            multi_class="ovr",
            average="macro",
            labels=np.arange(N_CLASSES)
        )
    except ValueError:
        metrics["macro_roc_auc_ovr"] = np.nan

    try:
        metrics["macro_average_precision"] = (
            average_precision_score(
                np.eye(N_CLASSES)[y_true],
                probabilities,
                average="macro"
            )
        )
    except ValueError:
        metrics["macro_average_precision"] = np.nan

    return metrics, predictions


# ============================================================
# 9. OUTER LOSO LOOP
# ============================================================

all_oof_neural = np.full(
    (len(y), N_CLASSES),
    np.nan,
    dtype=np.float64
)

all_oof_hybrid = np.full(
    (len(y), N_CLASSES),
    np.nan,
    dtype=np.float64
)

all_predictions = np.full(
    len(y),
    -1,
    dtype=np.int64
)

all_hybrid_predictions = np.full(
    len(y),
    -1,
    dtype=np.int64
)

assignment_count = np.zeros(len(y), dtype=np.int64)

fold_summaries = []

outer_fold_values = sorted(np.unique(folds).tolist())

for outer_fold in outer_fold_values:

    print("\n" + "=" * 65)
    print(f"OUTER LOSO FOLD: {outer_fold}")
    print("=" * 65)

    train_idx = np.flatnonzero(folds != outer_fold)
    test_idx = np.flatnonzero(folds == outer_fold)

    X_outer_train = X[train_idx]
    y_outer_train = y[train_idx]
    groups_outer_train = groups[train_idx]

    X_outer_test = X[test_idx]
    y_outer_test = y[test_idx]

    train_groups = set(groups_outer_train)
    test_groups = set(groups[test_idx])

    if not train_groups.isdisjoint(test_groups):
        raise AssertionError("Outer group leakage detected.")

    if len(test_groups) != 1:
        raise AssertionError(
            "Each LOSO test fold must contain exactly one scenario."
        )

    if len(np.unique(y_outer_train)) != N_CLASSES:
        raise AssertionError(
            "Outer training data does not contain all classes."
        )

    print("Training windows:", len(train_idx))
    print("Test windows:", len(test_idx))
    print("Held-out scenario:", list(test_groups)[0])

    # --------------------------------------------------------
    # INNER GROUPED OOF REPRESENTATIONS
    # --------------------------------------------------------

    oof_embeddings = np.full(
        (len(train_idx), 32),
        np.nan,
        dtype=np.float32
    )

    oof_neural_probabilities = np.full(
        (len(train_idx), N_CLASSES),
        np.nan,
        dtype=np.float32
    )

    inner_assignment = np.zeros(
        len(train_idx),
        dtype=np.int64
    )

    test_embeddings_from_inner_models = []
    test_probabilities_from_inner_models = []

    splitter = StratifiedGroupKFold(
        n_splits=INNER_FOLDS,
        shuffle=True,
        random_state=SEED + int(outer_fold)
    )

    inner_splits = list(
        splitter.split(
            X_outer_train,
            y_outer_train,
            groups_outer_train
        )
    )

    for inner_fold, (inner_train_idx, inner_val_idx) in enumerate(
        inner_splits,
        start=1
    ):

        print("\n" + "-" * 55)
        print(
            f"Outer {outer_fold} | "
            f"Inner {inner_fold}/{INNER_FOLDS}"
        )

        inner_train_groups = set(
            groups_outer_train[inner_train_idx]
        )

        inner_val_groups = set(
            groups_outer_train[inner_val_idx]
        )

        if not inner_train_groups.isdisjoint(inner_val_groups):
            raise AssertionError(
                "Inner group leakage detected."
            )

        if not inner_train_groups.isdisjoint(test_groups):
            raise AssertionError(
                "Outer test scenario entered inner training."
            )

        X_inner_train, X_inner_val = preprocess_data(
            X_outer_train[inner_train_idx],
            X_outer_train[inner_val_idx]
        )

        # Outer test is transformed using inner-training statistics.
        n_features = X_outer_train.shape[2]

        # Fit preprocessing objects again on inner training only.
        train_2d = X_outer_train[inner_train_idx].reshape(
            -1, n_features
        )

        test_2d = X_outer_test.reshape(
            -1, n_features
        )

        imputer = SimpleImputer(strategy="median")
        scaler = StandardScaler()

        train_imputed = imputer.fit_transform(train_2d)
        test_imputed = imputer.transform(test_2d)

        scaler.fit(train_imputed)

        test_scaled = scaler.transform(
            test_imputed
        ).reshape(
            -1, TIME_STEPS, n_features
        ).astype(np.float32)

        model = train_neural_model(
            X_inner_train,
            y_outer_train[inner_train_idx],
            seed=(
                SEED
                + int(outer_fold) * 100
                + inner_fold
            )
        )

        val_embeddings, val_probabilities = extract_outputs(
            model,
            X_inner_val
        )

        test_embeddings, test_probabilities = extract_outputs(
            model,
            test_scaled
        )

        oof_embeddings[inner_val_idx] = val_embeddings
        oof_neural_probabilities[inner_val_idx] = (
            val_probabilities
        )

        inner_assignment[inner_val_idx] += 1

        test_embeddings_from_inner_models.append(
            test_embeddings
        )

        test_probabilities_from_inner_models.append(
            test_probabilities
        )

        del model

    # Every outer-training window must receive exactly one OOF embedding.
    if not np.all(inner_assignment == 1):
        raise AssertionError(
            "Inner OOF assignment is incomplete or duplicated."
        )

    if not np.isfinite(oof_embeddings).all():
        raise AssertionError("Invalid OOF embeddings.")

    if not np.isfinite(oof_neural_probabilities).all():
        raise AssertionError("Invalid OOF probabilities.")

    # --------------------------------------------------------
    # XGBOOST META MODEL
    # --------------------------------------------------------

    print("\nTraining XGBoost meta-classifier...")

    xgb_model = XGBClassifier(
        n_estimators=250,
        max_depth=3,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=N_CLASSES,
        eval_metric="mlogloss",
        reg_lambda=1.0,
        random_state=SEED + int(outer_fold),
        n_jobs=-1
    )

    xgb_model.fit(
        oof_embeddings,
        y_outer_train
    )

    # Each inner model produces a test representation.
    # XGBoost predictions are averaged across those models.
    hybrid_test_predictions = []

    for test_embeddings in test_embeddings_from_inner_models:

        hybrid_test_predictions.append(
            xgb_model.predict_proba(test_embeddings)
        )

    hybrid_test_probabilities = np.mean(
        hybrid_test_predictions,
        axis=0
    )

    neural_test_probabilities = np.mean(
        test_probabilities_from_inner_models,
        axis=0
    )

    # --------------------------------------------------------
    # SAVE OUTER TEST PREDICTIONS
    # --------------------------------------------------------

    if np.any(assignment_count[test_idx] != 0):
        raise AssertionError(
            "An outer test window has already been assigned."
        )

    all_oof_neural[test_idx] = neural_test_probabilities
    all_oof_hybrid[test_idx] = hybrid_test_probabilities

    neural_predictions = np.argmax(
        neural_test_probabilities,
        axis=1
    )

    hybrid_predictions = np.argmax(
        hybrid_test_probabilities,
        axis=1
    )

    all_predictions[test_idx] = neural_predictions
    all_hybrid_predictions[test_idx] = hybrid_predictions

    assignment_count[test_idx] += 1

    prediction_frame = pd.DataFrame({
        "window_index": test_idx,
        "scenario": groups[test_idx],
        "fold": folds[test_idx],
        "true_label": y_outer_test,
        "neural_prediction": neural_predictions,
        "hybrid_prediction": hybrid_predictions
    })

    for class_id, class_name in enumerate(CLASS_NAMES):
        prediction_frame[
            f"neural_prob_{class_name}"
        ] = neural_test_probabilities[:, class_id]

        prediction_frame[
            f"hybrid_prob_{class_name}"
        ] = hybrid_test_probabilities[:, class_id]

    prediction_frame.to_csv(
        OUTPUT_DIR
        / f"trifuse_jammertest_predictions_fold_{outer_fold}.csv",
        index=False,
        encoding="utf-8-sig"
    )

    xgb_model.save_model(
        OUTPUT_DIR
        / f"trifuse_jammertest_xgboost_fold_{outer_fold}.json"
    )

    print("\nOuter fold completed.")
    print("Neural test probability shape:", neural_test_probabilities.shape)
    print("Hybrid test probability shape:", hybrid_test_probabilities.shape)


# ============================================================
# 10. AGGREGATED OOF EVALUATION
# ============================================================

print("\n" + "=" * 65)
print("AGGREGATED JAMMERTEST OOF EVALUATION")
print("=" * 65)

if not np.all(assignment_count == 1):
    raise AssertionError(
        "Every window must receive exactly one outer test prediction."
    )

if not np.isfinite(all_oof_neural).all():
    raise AssertionError("Neural OOF predictions are incomplete.")

if not np.isfinite(all_oof_hybrid).all():
    raise AssertionError("Hybrid OOF predictions are incomplete.")

neural_metrics, neural_predictions = calculate_metrics(
    y,
    all_oof_neural
)

hybrid_metrics, hybrid_predictions = calculate_metrics(
    y,
    all_oof_hybrid
)

print("\nTRIFUSE NEURAL MODEL")
print("-" * 45)

for metric, value in neural_metrics.items():
    print(f"{metric}: {value:.6f}")

print("\nNeural confusion matrix:")
print(confusion_matrix(
    y,
    neural_predictions,
    labels=np.arange(N_CLASSES)
))

print("\nNeural classification report:")
neural_report = classification_report(
    y,
    neural_predictions,
    labels=np.arange(N_CLASSES),
    target_names=CLASS_NAMES,
    zero_division=0
)
print(neural_report)


print("\nTRIFUSE + XGBOOST")
print("-" * 45)

for metric, value in hybrid_metrics.items():
    print(f"{metric}: {value:.6f}")

print("\nHybrid confusion matrix:")
print(confusion_matrix(
    y,
    hybrid_predictions,
    labels=np.arange(N_CLASSES)
))

print("\nHybrid classification report:")
hybrid_report = classification_report(
    y,
    hybrid_predictions,
    labels=np.arange(N_CLASSES),
    target_names=CLASS_NAMES,
    zero_division=0
)
print(hybrid_report)


# ============================================================
# 11. SAVE AGGREGATED RESULTS
# ============================================================

metrics_frame = pd.DataFrame([
    {"model": "TriFuse Neural", **neural_metrics},
    {"model": "TriFuse + XGBoost", **hybrid_metrics}
])

metrics_path = (
    OUTPUT_DIR
    / "trifuse_jammertest_aggregate_metrics.csv"
)

metrics_frame.to_csv(
    metrics_path,
    index=False,
    encoding="utf-8-sig"
)

oof_frame = pd.DataFrame({
    "window_index": np.arange(len(y)),
    "scenario": groups,
    "fold": folds,
    "true_label": y,
    "neural_prediction": neural_predictions,
    "hybrid_prediction": hybrid_predictions
})

for class_id, class_name in enumerate(CLASS_NAMES):
    oof_frame[
        f"neural_prob_{class_name}"
    ] = all_oof_neural[:, class_id]

    oof_frame[
        f"hybrid_prob_{class_name}"
    ] = all_oof_hybrid[:, class_id]

oof_path = (
    OUTPUT_DIR
    / "trifuse_jammertest_all_oof_predictions.csv"
)

oof_frame.to_csv(
    oof_path,
    index=False,
    encoding="utf-8-sig"
)

summary_path = (
    OUTPUT_DIR
    / "trifuse_jammertest_summary.txt"
)

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("JAMMERTEST TRIFUSE RESULTS\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Windows: {len(y)}\n")
    file.write(f"Scenarios: {len(np.unique(groups))}\n")
    file.write(f"Features: {FEATURE_COUNT}\n")
    file.write(f"Time steps: {TIME_STEPS}\n")
    file.write(f"Outer LOSO folds: {len(outer_fold_values)}\n")
    file.write(f"Inner folds: {INNER_FOLDS}\n\n")

    file.write("TRIFUSE NEURAL\n")
    file.write("-" * 40 + "\n")

    for metric, value in neural_metrics.items():
        file.write(f"{metric}: {value:.6f}\n")

    file.write("\n")
    file.write(neural_report)

    file.write("\n\nTRIFUSE + XGBOOST\n")
    file.write("-" * 40 + "\n")

    for metric, value in hybrid_metrics.items():
        file.write(f"{metric}: {value:.6f}\n")

    file.write("\n")
    file.write(hybrid_report)

print("\n" + "=" * 65)
print("TRIFUSE JAMMERTEST TRAINING COMPLETED")
print("=" * 65)

print("Metrics:", metrics_path)
print("OOF predictions:", oof_path)
print("Summary:", summary_path)
