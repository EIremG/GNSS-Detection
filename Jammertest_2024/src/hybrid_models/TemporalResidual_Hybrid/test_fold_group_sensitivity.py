import numpy as np
import pandas as pd
import torch

import train_temporal_residual as tr


TARGET_FOLD_GROUPS = {
    2: [
        "SPOOFING_16",
        "SPOOFING_22",
        "JAMMING_08",
        "JAMMING_09",
    ],
    3: [
        "SPOOFING_19",
        "SPOOFING_20",
        "SPOOFING_21",
    ],
}

FEATURES_TO_MODIFY = [
    "nav_cno_mean",
    "span1_max",
]

# Seconds elapsed from the beginning of each event.
# None means the entire event.
INTERVENTION_RANGES = {
    "SPOOFING_16": (150, 270),
    "SPOOFING_22": (0, None),
    "SPOOFING_19": (150, 270),
    "SPOOFING_20": (0, None),
    "SPOOFING_21": (150, 270),
    "JAMMING_08": (0, None),
    "JAMMING_09": (0, None),
}


def get_group_rows(group_array, timestamps, target_group):
    table = pd.DataFrame({
        "row": np.arange(len(group_array)),
        "group": group_array,
        "timestamp": timestamps,
    })

    table = table.sort_values(
        ["group", "timestamp"],
        kind="mergesort"
    )

    indices = table.loc[
        table["group"] == target_group,
        "row"
    ].to_numpy(dtype=int)

    return indices


def build_group_window_times(
    group_indices,
    timestamps,
    number_of_windows
):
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

    if len(start_times) != number_of_windows:
        raise ValueError(
            "Window/time alignment error: "
            f"{len(start_times)} != {number_of_windows}"
        )

    elapsed = (
        start_times - start_times.iloc[0]
    ).dt.total_seconds()

    return elapsed, start_times


def main():
    print("=" * 70)
    print("FOLD 2 / FOLD 3 GROUP SENSITIVITY TEST")
    print("=" * 70)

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
        raise ValueError("Missing RAWX timestamps!")

    group_array = np.asarray(groups).astype(str)
    fold_array = np.asarray(folds)
    y_array = np.asarray(y)

    all_results = []

    for target_fold, target_groups in TARGET_FOLD_GROUPS.items():

        print("\n" + "=" * 70)
        print(f"PROCESSING FOLD {target_fold}")
        print("=" * 70)

        tr.set_seed(42)

        train_rows = np.where(
            fold_array != target_fold
        )[0]

        # Rebuild the original feature pipeline.
        kalman = tr.create_kalman_features(
            X,
            groups,
            train_rows,
            timestamps
        )

        features = tr.prepare_features(
            X,
            kalman,
            train_rows
        )

        windows, labels, window_groups, window_folds = (
            tr.create_windows(
                features,
                y,
                groups,
                folds,
                timestamps
            )
        )

        test_mask = window_folds == target_fold

        X_test = windows[test_mask]
        y_test = labels[test_mask]
        groups_test = window_groups[
            test_mask
        ].astype(str)

        # Load the model trained for this fold.
        model = tr.TemporalResidualHybrid(
            input_features=X_test.shape[2]
        ).to(tr.DEVICE)

        checkpoint_path = (
            tr.RESULTS_DIR
            / f"temporal_model_fold_{target_fold}.pth"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        model.load_state_dict(checkpoint)
        model.eval()

        # Train the LightGBM head using only non-test-fold windows.
        train_mask = window_folds != target_fold

        train_repr = tr.extract_representations(
            model,
            windows[train_mask]
        )

        head = tr.LightGBMHead(random_state=42)
        head.fit(
            train_repr,
            labels[train_mask]
        )

        baseline_repr = tr.extract_representations(
            model,
            X_test
        )

        baseline_prob = head.predict_proba(
            baseline_repr
        )[:, 1]

        # Training-fold medians for the intervention.
        train_medians = {}

        for feature_name in FEATURES_TO_MODIFY:

            if feature_name not in X.columns:
                raise ValueError(
                    f"Missing feature: {feature_name}"
                )

            values = X.iloc[
                train_rows
            ][feature_name].to_numpy(dtype=float)

            values = values[np.isfinite(values)]

            if len(values) == 0:
                raise ValueError(
                    f"No valid training values: {feature_name}"
                )

            train_medians[feature_name] = float(
                np.median(values)
            )

        print("Training medians:", train_medians)

        for target_group in target_groups:

            print(f"\nTesting: {target_group}")

            focus_positions = np.where(
                groups_test == target_group
            )[0]

            if len(focus_positions) == 0:
                raise ValueError(
                    f"No test windows for {target_group}"
                )

            group_indices = get_group_rows(
                group_array,
                timestamps,
                target_group
            )

            elapsed, start_times = build_group_window_times(
                group_indices,
                timestamps,
                len(focus_positions)
            )

            lower, upper = INTERVENTION_RANGES[
                target_group
            ]

            if upper is None:
                window_mask = elapsed >= lower
                raw_mask = (
                    timestamps.iloc[group_indices]
                    .reset_index(drop=True)
                    .pipe(
                        lambda s: (
                            (s - s.iloc[0])
                            .dt.total_seconds()
                        )
                    ).to_numpy() >= lower
                )
                scope = "full_group"
            else:
                window_mask = (
                    (elapsed >= lower)
                    & (elapsed <= upper)
                )

                raw_elapsed = (
                    timestamps.iloc[group_indices]
                    .reset_index(drop=True)
                    - timestamps.iloc[group_indices].iloc[0]
                ).dt.total_seconds().to_numpy()

                raw_mask = (
                    (raw_elapsed >= lower)
                    & (raw_elapsed <= upper)
                )

                scope = f"{lower}-{upper}_seconds"

            selected_positions = focus_positions[
                window_mask.to_numpy()
            ]

            selected_elapsed = elapsed[
                window_mask
            ].reset_index(drop=True)

            if len(selected_positions) == 0:
                raise ValueError(
                    f"No selected windows for {target_group}"
                )

            local_rows = group_indices[raw_mask]

            if len(local_rows) == 0:
                raise ValueError(
                    f"No intervention rows for {target_group}"
                )

            # Copy the original raw feature table.
            X_modified = X.copy()

            for feature_name in FEATURES_TO_MODIFY:
                X_modified.loc[
                    local_rows,
                    feature_name
                ] = train_medians[feature_name]

            # Rebuild Kalman features, preprocessing and windows.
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
                modified_folds == target_fold
            )

            modified_test_windows = modified_windows[
                modified_test_mask
            ]

            modified_groups_test = modified_groups[
                modified_test_mask
            ].astype(str)

            if not np.array_equal(
                groups_test,
                modified_groups_test
            ):
                raise ValueError(
                    "Window group order changed!"
                )

            if not np.array_equal(
                y_test,
                modified_labels[modified_test_mask]
            ):
                raise ValueError(
                    "Window labels changed!"
                )

            modified_repr = tr.extract_representations(
                model,
                modified_test_windows
            )

            modified_prob = head.predict_proba(
                modified_repr
            )[:, 1]

            original_selected = baseline_prob[
                selected_positions
            ]

            modified_selected = modified_prob[
                selected_positions
            ]

            true_selected = y_test[
                selected_positions
            ]

            for i in range(len(selected_positions)):

                original_pred = int(
                    original_selected[i] >= 0.5
                )

                modified_pred = int(
                    modified_selected[i] >= 0.5
                )

                true_label = int(true_selected[i])

                original_correct = (
                    original_pred == true_label
                )

                modified_correct = (
                    modified_pred == true_label
                )

                all_results.append({
                    "fold": target_fold,
                    "event_group": target_group,
                    "intervention_scope": scope,
                    "elapsed_seconds": float(
                        selected_elapsed.iloc[i]
                    ),
                    "y_true": true_label,
                    "original_probability": float(
                        original_selected[i]
                    ),
                    "modified_probability": float(
                        modified_selected[i]
                    ),
                    "original_prediction": original_pred,
                    "modified_prediction": modified_pred,
                    "original_correct": int(
                        original_correct
                    ),
                    "modified_correct": int(
                        modified_correct
                    ),
                    "fixed": int(
                        not original_correct
                        and modified_correct
                    ),
                    "broken": int(
                        original_correct
                        and not modified_correct
                    ),
                    "probability_change": float(
                        modified_selected[i]
                        - original_selected[i]
                    )
                })

            print(
                f"Windows: {len(selected_positions)} | "
                f"Intervention rows: {len(local_rows)}"
            )

    # Save detailed results.
    result_df = pd.DataFrame(all_results)

    output_dir = (
        tr.RESULTS_DIR / "fold2_diagnostics"
    )
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    detail_path = (
        output_dir / "fold2_fold3_group_sensitivity.csv"
    )

    result_df.to_csv(
        detail_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Group-level summary.
    summary = result_df.groupby(
        ["fold", "event_group", "intervention_scope"],
        as_index=False
    ).agg(
        windows=("y_true", "size"),
        fixed=("fixed", "sum"),
        broken=("broken", "sum"),
        original_accuracy=("original_correct", "mean"),
        modified_accuracy=("modified_correct", "mean"),
        mean_abs_probability_change=(
            "probability_change",
            lambda s: s.abs().mean()
        )
    )

    summary_path = (
        output_dir / "fold2_fold3_group_sensitivity_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)
    print("GROUP SENSITIVITY SUMMARY")
    print("=" * 70)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nDetailed results:")
    print(detail_path)

    print("\nSummary:")
    print(summary_path)


if __name__ == "__main__":
    main()
