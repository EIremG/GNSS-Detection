
import numpy as np
import pandas as pd
import torch
import train_temporal_residual as tr


def to_numpy(values):
    if hasattr(values, "to_numpy"):
        return values.to_numpy()
    return np.asarray(values)


def main():
    print("=" * 65)
    print("FOLD 2 - HAM OZELLIK DUYARLILIK ANALIZI")
    print("=" * 65)

    tr.set_seed(42)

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

    fold = 2
    fold_array = to_numpy(folds)

    train_rows = np.where(fold_array != fold)[0]

    # Model ve Fold 2 verileri
    kalman_features = tr.create_kalman_features(
        X, groups, train_rows, timestamps
    )

    features = tr.prepare_features(
        X, kalman_features, train_rows
    )

    X_windows, y_windows, window_groups, window_folds = (
        tr.create_windows(
            features, y, groups, folds, timestamps
        )
    )

    train_mask = window_folds != fold
    test_mask = window_folds == fold

    X_train = X_windows[train_mask]
    y_train = y_windows[train_mask]
    X_test = X_windows[test_mask]
    y_test = y_windows[test_mask]

    test_groups = window_groups[test_mask]

    # Kayitli sinir agini yukle
    model = tr.TemporalResidualHybrid(
        input_features=X_train.shape[2]
    ).to(tr.DEVICE)

    checkpoint = torch.load(
        tr.RESULTS_DIR / "temporal_model_fold_2.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    # LightGBM basligini ayni sekilde yeniden egit
    train_repr = tr.extract_representations(model, X_train)
    test_repr = tr.extract_representations(model, X_test)

    head = tr.LightGBMHead(random_state=42)
    head.fit(train_repr, y_train)

    baseline_prob = head.predict_proba(test_repr)[:, 1]
    baseline_pred = (baseline_prob >= 0.5).astype(int)

    baseline = pd.DataFrame({
        "event_group": test_groups,
        "y_true": y_test,
        "probability": baseline_prob,
        "prediction": baseline_pred
    })

    focus_groups = ["SPOOFING_16", "SPOOFING_22"]

    print("\nReferans tahminler:")
    for group_name in focus_groups:
        part = baseline[baseline["event_group"] == group_name]
        fp = (
            (part["y_true"] == 0) &
            (part["prediction"] == 1)
        ).sum()

        print(
            f"{group_name}: {len(part)} pencere, "
            f"{fp} yanlis pozitif"
        )

    results = []

    # Her ham ozelligi tek tek test et
    for feature_index, feature_name in enumerate(X.columns):

        print(
            f"\n[{feature_index + 1}/{len(X.columns)}] "
            f"Test ediliyor: {feature_name}"
        )

        X_perturbed = X.copy()

        # Yalnizca egitim verisindeki medyan kullanilir
        train_values = X.iloc[train_rows][feature_name].to_numpy(
            dtype=float
        )

        valid_values = train_values[np.isfinite(train_values)]

        if len(valid_values) == 0:
            print("Atlandi: egitim verisinde gecerli deger yok.")
            continue

        train_median = np.median(valid_values)

        # Test satirlarinda ilgili ozelligi sabitle
        col_index = X.columns.get_loc(feature_name)

        X_perturbed.iloc[
            np.where(fold_array == fold)[0],
            col_index
        ] = train_median

        # Kalman ozelliklerini de yeniden hesapla
        perturbed_kalman = tr.create_kalman_features(
            X_perturbed,
            groups,
            train_rows,
            timestamps
        )

        perturbed_features = tr.prepare_features(
            X_perturbed,
            perturbed_kalman,
            train_rows
        )

        perturbed_windows, perturbed_y, perturbed_groups, perturbed_folds = (
            tr.create_windows(
                perturbed_features,
                y,
                groups,
                folds,
                timestamps
            )
        )

        perturbed_test_mask = perturbed_folds == fold

        perturbed_X_test = perturbed_windows[perturbed_test_mask]
        perturbed_test_y = perturbed_y[perturbed_test_mask]
        perturbed_test_groups = perturbed_groups[perturbed_test_mask]

        # Pencere sirasi ve etiketleri kontrol et
        if not np.array_equal(
            baseline["event_group"].astype(str).to_numpy(),
            perturbed_test_groups.astype(str)
        ):
            raise ValueError(
                f"{feature_name}: Grup sirasi degisti!"
            )

        if not np.array_equal(
            baseline["y_true"].to_numpy(),
            perturbed_test_y
        ):
            raise ValueError(
                f"{feature_name}: Etiketler degisti!"
            )

        # Degistirilmis verinin temsillerini cikar
        perturbed_repr = tr.extract_representations(
            model,
            perturbed_X_test
        )

        perturbed_prob = head.predict_proba(
            perturbed_repr
        )[:, 1]

        perturbed_pred = (
            perturbed_prob >= 0.5
        ).astype(int)

        # Grup bazinda degisimleri hesapla
        for group_name in focus_groups:

            mask = (
                baseline["event_group"].astype(str).to_numpy()
                == group_name
            )

            true_values = baseline.loc[mask, "y_true"].to_numpy()
            old_prob = baseline.loc[mask, "probability"].to_numpy()
            old_pred = baseline.loc[mask, "prediction"].to_numpy()

            new_prob = perturbed_prob[mask]
            new_pred = perturbed_pred[mask]

            old_fp = int(
                ((true_values == 0) & (old_pred == 1)).sum()
            )

            new_fp = int(
                ((true_values == 0) & (new_pred == 1)).sum()
            )

            results.append({
                "feature": feature_name,
                "event_group": group_name,
                "baseline_fp": old_fp,
                "perturbed_fp": new_fp,
                "fp_reduction": old_fp - new_fp,
                "mean_probability_change": float(
                    np.mean(new_prob - old_prob)
                ),
                "mean_absolute_probability_change": float(
                    np.mean(np.abs(new_prob - old_prob))
                )
            })

    result_df = pd.DataFrame(results)

    output_dir = tr.RESULTS_DIR / "fold2_diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)

    result_df.to_csv(
        output_dir / "raw_feature_sensitivity_by_group.csv",
        index=False,
        encoding="utf-8-sig"
    )

    summary = (
        result_df.groupby("feature")
        .agg(
            toplam_fp_azalmasi=("fp_reduction", "sum"),
            ortalama_mutlak_olasilik_degisim=(
                "mean_absolute_probability_change", "mean"
            )
        )
        .sort_values(
            ["toplam_fp_azalmasi",
             "ortalama_mutlak_olasilik_degisim"],
            ascending=False
        )
        .reset_index()
    )

    summary.to_csv(
        output_dir / "raw_feature_sensitivity_summary.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 65)
    print("EN ETKILI 20 HAM OZELLIK")
    print("=" * 65)

    print(summary.head(20).to_string(index=False))

    print("\nDosyalar kaydedildi:")
    print(output_dir)

    print("\nANALIZ TAMAMLANDI.")


if __name__ == "__main__":
    main()
