
import random
from pathlib import Path

import numpy as np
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
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier

from trifuse_model import TriFuseCNNGRU


# ==================================================
# 1. GENEL AYARLAR
# ==================================================

SEED = 42
EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 10
INNER_FOLDS = 3

DEVICE = torch.device("cpu")

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "trifuse_windows_5s_stride2.npz"

OUTPUT_DIR = BASE_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)


# ==================================================
# 2. TEKRARLANABİLİRLİK
# ==================================================

def set_seed(seed):

    seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ==================================================
# 3. VERİ YÜKLEME
# ==================================================

data = np.load(DATA_PATH, allow_pickle=True)

X = data["X"].astype(np.float32)
y = data["y"].astype(np.int64)
groups = data["groups"]
folds = data["folds"]

FEATURE_COUNT = X.shape[2]
TIME_STEPS = X.shape[1]

print("=" * 60)
print("TRIFUSE-CNN-GRU EĞİTİMİ")
print("=" * 60)

print("Veri boyutu:", X.shape)
print("Özellik sayısı:", FEATURE_COUNT)
print("Zaman adımı:", TIME_STEPS)
print("Grup sayısı:", len(np.unique(groups)))
print("Cihaz:", DEVICE)


# ==================================================
# 4. SINIFLANDIRMA MODELİ
# ==================================================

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
            nn.Linear(16, 2)
        )

    def forward(self, x):

        representation = self.encoder(x)

        return self.classifier(representation)


print("\nModel sınıfı başarıyla tanımlandı.")

# ==================================================
# 5. ÖN İŞLEME FONKSİYONU
# ==================================================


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

    return train_scaled, other_scaled, imputer, scaler



# ==================================================
# 6. SABİT EPOCH İLE EĞİTİM FONKSİYONU
# ==================================================

def train_neural_model(
    X_train,
    y_train,
    seed,
    model_save_path,
    epochs=30
):

    set_seed(seed)

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    class_counts = np.bincount(
        y_train,
        minlength=2
    )

    class_weights = (
        len(y_train) /
        (2.0 * np.maximum(class_counts, 1))
    )

    weights_tensor = torch.tensor(
        class_weights,
        dtype=torch.float32
    )

    model = TriFuseClassifier().to(DEVICE)

    criterion = nn.CrossEntropyLoss(
        weight=weights_tensor
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    for epoch in range(epochs):

        model.train()

        total_loss = 0.0

        for batch_X, batch_y in train_loader:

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

            total_loss += loss.item()

        average_loss = total_loss / len(train_loader)

        print(
            f"Epoch {epoch + 1:02d}/{epochs} | "
            f"Train Loss: {average_loss:.4f}"
        )

    torch.save(
        model.state_dict(),
        model_save_path
    )

    model.eval()

    return model

# ==================================================
# 7. SINIF OLASILIĞI ÇIKARMA
# ==================================================

def extract_probabilities(model, X_data):

    dataset = TensorDataset(
        torch.tensor(X_data, dtype=torch.float32)
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    probabilities = []

    model.eval()

    with torch.no_grad():

        for (batch_X,) in loader:

            batch_X = batch_X.to(DEVICE)

            logits = model(batch_X)

            probs = torch.softmax(logits, dim=1)

            # Jamming sınıfının olasılığı
            jamming_prob = probs[:, 1]

            probabilities.append(
                jamming_prob.cpu().numpy()
            )

    return np.concatenate(probabilities, axis=0)


print("Sınıf olasılığı çıkarma fonksiyonu tanımlandı.")


# ==================================================
# 8. OOF SINIF OLASILIĞI ÜRETİMİ
# ==================================================


def create_oof_and_test_probabilities(
    X_outer_train,
    y_outer_train,
    groups_outer_train,
    X_outer_test,
    outer_fold
):

    REPEATS = 3

    n_train = len(X_outer_train)
    n_test = len(X_outer_test)

    # Her eğitim örneği için 3 ayrı OOF tahmini
    oof_probabilities = np.zeros(
        (n_train, REPEATS),
        dtype=np.float32
    )

    # Dış test örnekleri için 3 tekrar x 3 iç model
    test_probabilities = []

    for repeat in range(REPEATS):

        print(
            f"\nDış fold {outer_fold} | "
            f"Tekrar {repeat + 1}/{REPEATS}"
        )

        splitter = StratifiedGroupKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=SEED + outer_fold * 100 + repeat
        )

        assigned = np.zeros(n_train, dtype=bool)

        for inner_fold, (train_idx, val_idx) in enumerate(
            splitter.split(
                X_outer_train,
                y_outer_train,
                groups_outer_train
            ),
            start=1
        ):

            print(f"  İç fold {inner_fold}/{INNER_FOLDS}")

            # Grup sızıntısı kontrolü
            train_groups = set(
                groups_outer_train[train_idx]
            )

            val_groups = set(
                groups_outer_train[val_idx]
            )

            assert train_groups.isdisjoint(val_groups)

            # Yalnızca iç eğitim verisiyle ön işleme
            X_inner_train, X_inner_val, preprocess_imputer, preprocess_scaler = preprocess_data(
                X_outer_train[train_idx],
                X_outer_train[val_idx]
            )

            # Dış test verisini de aynı iç eğitim
            # ön işleme nesneleriyle dönüştür
            n_features = X_outer_train.shape[2]

            test_2d = X_outer_test.reshape(
                -1, n_features
            )

            test_imputed = preprocess_imputer.transform(
                test_2d
            )

            test_scaled = preprocess_scaler.transform(
                test_imputed
            ).reshape(
                -1, TIME_STEPS, n_features
            ).astype(np.float32)

            # Modeli eğit
            model_path = (
                OUTPUT_DIR /
                f"temp_f{outer_fold}_r{repeat}_i{inner_fold}.pt"
            )

            model = train_neural_model(
                X_inner_train,
                y_outer_train[train_idx],
                seed=(
                    SEED
                    + outer_fold * 1000
                    + repeat * 100
                    + inner_fold
                ),
                model_save_path=model_path,
                epochs=30
            )

            # Görmediği eğitim örneklerinin OOF tahmini
            val_probs = extract_probabilities(
                model,
                X_inner_val
            )

            oof_probabilities[val_idx, repeat] = val_probs
            assigned[val_idx] = True

            # Dış test tahmini
            test_probs = extract_probabilities(
                model,
                test_scaled
            )

            test_probabilities.append(test_probs)

            del model

            if model_path.exists():
                model_path.unlink()

        assert np.all(assigned), (
            "Bazı eğitim örnekleri için OOF tahmini üretilemedi."
        )

    test_probabilities = np.column_stack(
        test_probabilities
    )

    print("\nOOF boyutu:", oof_probabilities.shape)
    print("Test tahmin boyutu:", test_probabilities.shape)

    return oof_probabilities, test_probabilities


# ==================================================
# 9. MODEL DEĞERLENDİRME
# ==================================================

def evaluate_model(y_true, probabilities, model_name):

    predictions = (probabilities >= 0.5).astype(int)

    results = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_true, predictions),
        "Balanced Accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_true, probabilities
        ),
        "PR-AUC": average_precision_score(
            y_true, probabilities
        )
    }

    print(f"\n{model_name}")
    print("-" * 45)

    for metric, value in results.items():

        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions))

    return results


# ==================================================
# 10. DIŞ FOLD DÖNGÜSÜ
# ==================================================

all_results = []
all_predictions = []

for outer_fold in sorted(np.unique(folds)):

    print("\n" + "=" * 60)
    print(f"DIŞ FOLD {outer_fold} BAŞLIYOR")
    print("=" * 60)

    set_seed(SEED + int(outer_fold))

    train_mask = folds != outer_fold
    test_mask = folds == outer_fold

    X_outer_train = X[train_mask]
    y_outer_train = y[train_mask]
    groups_outer_train = groups[train_mask]

    X_outer_test = X[test_mask]
    y_outer_test = y[test_mask]

    # A. OOF ve dış test tahminlerini üret
    oof_probabilities, test_probabilities = (
        create_oof_and_test_probabilities(
            X_outer_train,
            y_outer_train,
            groups_outer_train,
            X_outer_test,
            outer_fold
        )
    )

    # B. OOF tahminlerini XGBoost eğitimine hazırla
    oof_mean = oof_probabilities.mean(axis=1).reshape(-1, 1)

    # C. XGBoost eğitimi
    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=(
        np.sum(y_outer_train == 0) /
        max(np.sum(y_outer_train == 1), 1)
     ),
        random_state=SEED + outer_fold,
        n_jobs=-1
    )

    xgb_model.fit(oof_mean, y_outer_train)

    # D. Her iç modelin test tahminini XGBoost'tan geçir
    neural_test_probabilities = test_probabilities.mean(axis=1)

    hybrid_test_probabilities = xgb_model.predict_proba(
    neural_test_probabilities.reshape(-1, 1)
    )[:, 1]  

    # E. Sinir ağı test olasılıklarının ortalaması
    neural_test_probabilities = np.mean(
        test_probabilities,
        axis=1
    )

    # F. Sinir ağı değerlendirmesi
    neural_results = evaluate_model(
        y_outer_test,
        neural_test_probabilities,
        f"TriFuse Neural Fold {outer_fold}"
    )

    # G. Hibrit model değerlendirmesi
    hybrid_results = evaluate_model(
        y_outer_test,
        hybrid_test_probabilities,
        f"TriFuse + XGBoost Fold {outer_fold}"
    )

    all_results.append(neural_results)
    all_results.append(hybrid_results)



    # H. Tahminleri kaydet
    fold_predictions = np.column_stack([
        y_outer_test,
        neural_test_probabilities,
        hybrid_test_probabilities
    ])

    np.savetxt(
        OUTPUT_DIR / f"predictions_fold_{outer_fold}.csv",
        fold_predictions,
        delimiter=",",
        header=(
            "true_label,"
            "neural_jamming_probability,"
            "hybrid_jamming_probability"
        ),
        comments="",
        fmt="%.8f"
    )

    neural_predicted = (neural_test_probabilities >= 0.5).astype(int)
    hybrid_predicted = (hybrid_test_probabilities >= 0.5).astype(int)

    prediction_classes = np.column_stack([
        neural_predicted,
        hybrid_predicted
    ])

    np.savetxt(
        OUTPUT_DIR / f"prediction_classes_fold_{outer_fold}.csv",
        prediction_classes,
        delimiter=",",
        header="neural_prediction,hybrid_prediction",
        comments="",
        fmt="%d"
    )

    xgb_model.save_model(
        OUTPUT_DIR / f"xgboost_fold_{outer_fold}.json"
    )

    print(f"\nDış fold {outer_fold} tamamlandı.")


# ==================================================
# 11. SONUÇLARI KAYDET
# ==================================================

import pandas as pd

results_df = pd.DataFrame(all_results)

results_path = OUTPUT_DIR / "trifuse_results.csv"

results_df.to_csv(
    results_path,
    index=False,
    encoding="utf-8-sig"
)
# Fold bazında kaydedilen tahmin dosyaları zaten mevcut.
# Birleştirme için all_predictions kullanılmayacak.


print("\n" + "=" * 60)
print("TÜM DIŞ FOLD EĞİTİMLERİ TAMAMLANDI")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nSonuç dosyası:", results_path)


# ==================================================
# 11. SONUÇLARI KAYDET
# ==================================================

import pandas as pd

results_df = pd.DataFrame(all_results)

results_path = OUTPUT_DIR / "trifuse_results.csv"

results_df.to_csv(
    results_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("TÜM DIŞ FOLD EĞİTİMLERİ TAMAMLANDI")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nSonuç dosyası:", results_path)
