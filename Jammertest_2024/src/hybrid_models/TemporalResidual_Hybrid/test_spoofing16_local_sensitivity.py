
import numpy as np
import pandas as pd
import torch

import train_temporal_residual as tr


TARGET_GROUP = "SPOOFING_16"
TARGET_FOLD = 2

FEATURE_COMBINATIONS = [
    ("nav_cno_mean", "span1_max"),
    ("nav_cno_mean", "span1_std"),
    ("span1_max", "span1_std"),
    ("nav_cno_mean", "span1_max", "span1_std")
]


def main():

    print("=" * 65)
    print("SPOOFING_16 - BIRLESIK OZELLIK DUYARLILIK TESTI")
    print("=" * 65)

    tr.set_seed(42)

    # Veri setini yükle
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
        raise ValueError("RAWX timestamp eksik!")

    fold_array = np.asarray(folds)
    group_array = np.asarray(groups).astype(str)

    train_rows = np.where(fold_array != TARGET_FOLD)[0]

    # Orijinal özellikleri hazırla
    kalman = tr.create_kalman_features(
        X, groups, train_rows, timestamps
    )

    features = tr.prepare_features(
        X, kalman, train_rows
    )

    windows, labels, window_groups, window_folds = (
        tr.create_windows(
            features, y, groups, folds, timestamps
        )
    )

    test_mask = window_folds == TARGET_FOLD

    X_test = windows[test_mask]
    groups_test = window_groups[test_mask].astype(str)

    # Eğitilmiş temporal modeli yükle
    model = tr.TemporalResidualHybrid(
        input_features=X_test.shape[2]
    ).to(tr.DEVICE)

    checkpoint = torch.load(
        tr.RESULTS_DIR / "temporal_model_fold_2.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    # LightGBM başlığını önceki analizle aynı şekilde eğit
    train_mask = window_folds != TARGET_FOLD

    train_repr = tr.extract_representations(
        model, windows[train_mask]
    )

    head = tr.LightGBMHead(random_state=42)
    head.fit(train_repr, labels[train_mask])

    # Orijinal tahminler
    baseline_repr = tr.extract_representations(
        model, X_test
    )

    baseline_prob = head.predict_proba(
        baseline_repr
    )[:, 1]

    # SPOOFING_16 pencerelerini seç
    focus_positions = np.where(
        groups_test == TARGET_GROUP
    )[0]

    if len(focus_positions) == 0:
        raise ValueError("SPOOFING_16 penceresi bulunamadi!")

    # Pencere başlangıç zamanlarını yeniden oluştur
    order_table = pd.DataFrame({
        "row": np.arange(len(X)),
        "group": group_array,
        "timestamp": timestamps
    }).sort_values(
        ["group", "timestamp"],
        kind="mergesort"
    )

    ordered_indices = order_table["row"].to_numpy()

    group_indices = ordered_indices[
        group_array[ordered_indices] == TARGET_GROUP
    ]

    group_times = timestamps.iloc[
        group_indices
    ].reset_index(drop=True)

    starts = np.arange(
        0,
        len(group_indices) - tr.SEQUENCE_LENGTH + 1,
        tr.STRIDE
    )

    start_times = group_times.iloc[
        starts
    ].reset_index(drop=True)

    if len(start_times) != len(focus_positions):
        raise ValueError(
            "Pencere zamanlari ile tahmin sayisi eslesmiyor!"
        )

    elapsed = (
        start_times - start_times.iloc[0]
    ).dt.total_seconds()

    # 02:30 - 04:30 aralığındaki pencereleri seç
    time_mask = (
        (elapsed >= 150) &
        (elapsed <= 270)
    ).to_numpy()

    selected_positions = focus_positions[time_mask]

    selected_elapsed = elapsed[
        time_mask
    ].reset_index(drop=True)

    selected_baseline = baseline_prob[
        selected_positions
    ]

    # Müdahale uygulanacak ham kayıtları belirle
    target_group_rows = np.where(
        group_array == TARGET_GROUP
    )[0]

    group_elapsed = (
        timestamps.iloc[target_group_rows].reset_index(drop=True)
        - timestamps.iloc[target_group_rows].iloc[0]
    ).dt.total_seconds().to_numpy()

    local_rows = target_group_rows[
        (group_elapsed >= 150) &
        (group_elapsed <= 270)
    ]

    # Eğitim verisinden medyanları hesapla
    train_medians = {}

    all_features = set(
        feature
        for combination in FEATURE_COMBINATIONS
        for feature in combination
    )

    for feature_name in all_features:

        if feature_name not in X.columns:
            raise ValueError(
                f"Ozellik bulunamadi: {feature_name}"
            )

        values = X.iloc[
            train_rows
        ][feature_name].to_numpy(dtype=float)

        values = values[np.isfinite(values)]

        if len(values) == 0:
            raise ValueError(
                f"{feature_name} icin egitim degeri yok!"
            )

        train_medians[feature_name] = float(
            np.median(values)
        )

    # Birleşik müdahale deneyleri
    results = []

    for combination in FEATURE_COMBINATIONS:

        combination_name = " + ".join(combination)

        print("\n" + "-" * 65)
        print(f"Test ediliyor: {combination_name}")

        X_modified = X.copy()

        # Kombinasyondaki özellikleri aynı anda değiştir
        for feature_name in combination:

            X_modified.loc[
                local_rows, feature_name
            ] = train_medians[feature_name]

        # Kalman ve ön işleme
        modified_kalman = tr.create_kalman_features(
            X_modified,
            groups,
            train_rows,
            timestamps
        )

        modified_features = tr.prepare_features(
            X_modified,
            modified_kalman,
            train_rows
        )

        # Pencereleri yeniden oluştur
        (
            modified_windows,
            modified_labels,
            modified_groups,
            modified_folds
        ) = tr.create_windows(
            modified_features,
            y,
            groups,
            folds,
            timestamps
        )

        modified_test_mask = (
            modified_folds == TARGET_FOLD
        )

        modified_test_windows = modified_windows[
            modified_test_mask
        ]

        modified_groups_test = (
            modified_groups[modified_test_mask].astype(str)
        )

        if not np.array_equal(
            groups_test,
            modified_groups_test
        ):
            raise ValueError(
                "Pencere sirasi degisti!"
            )

        # Yeni temsilleri ve olasılıkları hesapla
        modified_repr = tr.extract_representations(
            model,
            modified_test_windows
        )

        modified_prob = head.predict_proba(
            modified_repr
        )[:, 1]

        local_modified = modified_prob[
            selected_positions
        ]

        # Sonuçları kaydet
        for i in range(len(selected_positions)):

            results.append({
                "combination": combination_name,
                "elapsed_time": str(
                    pd.to_timedelta(
                        int(selected_elapsed.iloc[i]),
                        unit="s"
                    )
                ),
                "original_probability": float(
                    selected_baseline[i]
                ),
                "modified_probability": float(
                    local_modified[i]
                ),
                "original_prediction": int(
                    selected_baseline[i] >= 0.5
                ),
                "modified_prediction": int(
                    local_modified[i] >= 0.5
                ),
                "probability_change": float(
                    local_modified[i] - selected_baseline[i]
                )
            })

    # Sonuç tablosu
    result_df = pd.DataFrame(results)

    # Ayrı çıktı dosyası
    output_dir = (
        tr.RESULTS_DIR / "fold2_diagnostics"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_file = (
        output_dir / "spoofing16_combined_sensitivity.csv"
    )

    result_df.to_csv(
        output_file,
        index=False,
        encoding="utf-8-sig"
    )

    # Özet
    print("\n" + "=" * 65)
    print("BIRLESIK MUDAHALE OZETI")
    print("=" * 65)

    for combination_name, part in result_df.groupby(
        "combination",
        sort=False
    ):

        changed = (
            part["original_prediction"]
            != part["modified_prediction"]
        ).sum()

        mean_change = (
            part["probability_change"].abs().mean()
        )

        print(f"\n{combination_name}")

        print(
            f"Degisen tahmin: {changed} / {len(part)}"
        )

        print(
            "Ortalama mutlak olasilik degisimi:",
            round(mean_change, 6)
        )

    print("\nSonuclar kaydedildi:")
    print(output_file)


if __name__ == "__main__":
    main()
