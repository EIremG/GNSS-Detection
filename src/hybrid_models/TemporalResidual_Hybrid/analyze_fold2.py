
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import train_temporal_residual as tr


def main():

    print("=" * 60)
    print("FOLD 2 - MODEL YENİDEN OLUŞTURMA")
    print("=" * 60)

    tr.set_seed(42)

    # 1. Veriyi yükle
    X, y, groups, folds = tr.load_dataset()

    timestamp_df = pd.read_csv(
        tr.DATA_PATH,
        usecols=["rawx_timestamp"],
        dtype=str,
        encoding="utf-8-sig"
    )

    timestamps = pd.to_datetime(
        timestamp_df["rawx_timestamp"],
        errors="coerce"
    )

    if timestamps.isna().any():
        raise ValueError("Eksik RAWX timestamp bulundu.")

    # 2. Fold 2 eğitim/test satırlarını belirle
    fold = 2

    train_rows = np.where(
        folds.to_numpy() != fold
    )[0]

    # 3. Kalman özelliklerini yeniden oluştur
    kalman_features = tr.create_kalman_features(
        X,
        groups,
        train_rows,
        timestamps
    )

    # 4. Eksik değer doldurma ve ölçekleme
    features = tr.prepare_features(
        X,
        kalman_features,
        train_rows
    )

    # 5. Aynı zamansal pencereleri oluştur
    (
        X_windows,
        y_windows,
        window_groups,
        window_folds
    ) = tr.create_windows(
        features,
        y,
        groups,
        folds,
        timestamps
    )

    train_mask = window_folds != fold
    test_mask = window_folds == fold

    X_train = X_windows[train_mask]
    y_train = y_windows[train_mask]

    X_test = X_windows[test_mask]
    y_test = y_windows[test_mask]

    test_groups = window_groups[test_mask]

    print("\nTrain pencereleri:", len(X_train))
    print("Test pencereleri:", len(X_test))
    print("Giriş özellik sayısı:", X_train.shape[2])

    # 6. Kayıtlı sinir ağını yükle
    model = tr.TemporalResidualHybrid(
        input_features=X_train.shape[2]
    ).to(tr.DEVICE)

    checkpoint = (
        tr.RESULTS_DIR / "temporal_model_fold_2.pth"
    )

    state_dict = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    print("\nKayıtlı sinir ağı yüklendi.")

    # 7. 32 boyutlu temsilleri çıkar
    train_repr = tr.extract_representations(
        model,
        X_train
    )

    test_repr = tr.extract_representations(
        model,
        X_test
    )

    print("Train temsil boyutu:", train_repr.shape)
    print("Test temsil boyutu:", test_repr.shape)

    # 8. LightGBM katmanını yeniden eğit
    head = tr.LightGBMHead(random_state=42)

    head.fit(
        train_repr,
        y_train
    )

    probabilities = head.predict_proba(
        test_repr
    )[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    # 9. Eski tahminlerle karşılaştır
    old_path = (
        tr.RESULTS_DIR /
        "temporal_residual_predictions.csv"
    )

    old = pd.read_csv(old_path)
    old = old[old["fold"] == fold].reset_index(drop=True)

    new = pd.DataFrame({
        "event_group": test_groups,
        "y_true": y_test,
        "y_probability": probabilities,
        "y_predicted": predictions
    })

    if len(old) != len(new):
        raise ValueError(
            f"Pencere sayısı uyuşmuyor: "
            f"eski={len(old)}, yeni={len(new)}"
        )

    group_match = np.array_equal(
        old["event_group"].astype(str).to_numpy(),
        new["event_group"].astype(str).to_numpy()
    )

    label_match = np.array_equal(
        old["y_true"].to_numpy(),
        new["y_true"].to_numpy()
    )

    probability_diff = np.abs(
        old["y_probability"].to_numpy()
        - new["y_probability"].to_numpy()
    )

    prediction_match = np.array_equal(
        old["y_predicted"].to_numpy(),
        new["y_predicted"].to_numpy()
    )

    print("\n" + "=" * 60)
    print("YENİDEN OLUŞTURMA KARŞILAŞTIRMASI")
    print("=" * 60)

    print("Grup sırası eşleşiyor:", group_match)
    print("Etiketler eşleşiyor:", label_match)
    print("Tahmin sınıfları eşleşiyor:", prediction_match)
    print("En büyük olasılık farkı:", probability_diff.max())
    print("Ortalama olasılık farkı:", probability_diff.mean())

    # 10. Ayrı tanı klasörüne kaydet
    output_dir = tr.RESULTS_DIR / "fold2_diagnostics"
    output_dir.mkdir(exist_ok=True)

    new.to_csv(
        output_dir / "fold2_reconstructed_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    importance = pd.DataFrame({
        "latent_feature": [
            f"latent_{i+1}" for i in range(32)
        ],
        "importance": head.get_feature_importance()
    }).sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        output_dir / "fold2_latent_importance.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nLatent özellik önemleri:")
    print(importance.to_string(index=False))

    print("\nTanı dosyaları kaydedildi:")
    print(output_dir)

    if not (group_match and label_match and prediction_match):
        print("\nUYARI: Yeniden oluşturma tam eşleşmedi.")
        print("Ham özellik önem analizine henüz geçmeyelim.")
    else:
        print("\nBAŞARILI: Fold 2 tahminleri eşleşti.")
        print("Ham özellik önem analizine geçebiliriz.")


if __name__ == "__main__":
    main()
