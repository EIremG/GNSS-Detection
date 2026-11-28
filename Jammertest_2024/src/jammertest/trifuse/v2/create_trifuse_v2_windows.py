
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = (
    BASE_DIR / "data" / "trifuse_v2_aligned_records.npz"
)

OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = (
    OUTPUT_DIR / "trifuse_v2_windows_5s_stride2.npz"
)

WINDOW_SIZE = 5
STRIDE = 2
MAX_GAP_SECONDS = 2.0

CLASS_NAMES = [
    "JAMMING",
    "SPOOFING",
    "JAMMING+SPOOFING"
]


def main():

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    data = np.load(INPUT_PATH, allow_pickle=False)

    X_rf = data["X_rf"].astype(np.float32)
    X_nav_all = data["X_nav"].astype(np.float32)

    nav_names = data["nav_feature_names"].astype(str)
    keep_nav = nav_names != "flags"

    X_nav = X_nav_all[:, keep_nav]

    nav_feature_names = nav_names[keep_nav]

    y = data["y"].astype(np.int64)
    groups = data["groups"].astype(str)
    folds = data["folds"].astype(np.int64)

    timestamps = pd.to_datetime(
        data["timestamps"],
        errors="coerce"
    )

    source_indices = data["source_indices"].astype(np.int64)

    if X_rf.shape[1] != 14:
        raise ValueError("RF özelliği 14 olmalı.")

    if X_nav.shape[1] != 13:
        raise ValueError(
            f"NAV özelliği 13 olmalı: {X_nav.shape[1]}"
        )

    if timestamps.isna().any():
        raise ValueError("Geçersiz zaman damgası bulundu.")

    if not np.isfinite(X_rf).all():
        raise ValueError("RF verisinde NaN veya Inf var.")

    # NAV mask: her kayıtta gözlemlenebilen NAV
    # özelliklerinin oranı.
    nav_mask = np.isfinite(X_nav).mean(
        axis=1
    ).astype(np.float32)

    windows_rf = []
    windows_nav = []
    windows_mask = []

    labels = []
    window_groups = []
    window_folds = []
    window_times = []
    record_times = []
    window_source_indices = []

    gap_split_count = 0
    short_segment_count = 0

    for scenario in pd.unique(groups):

        row_indices = np.flatnonzero(
            groups == scenario
        )

        order_frame = pd.DataFrame({
            "index": row_indices,
            "timestamp": timestamps[row_indices],
            "source_index": source_indices[row_indices]
        })

        order = order_frame.sort_values(
            ["timestamp", "source_index"],
            kind="stable"
        )["index"].to_numpy()

        scenario_rf = X_rf[order]
        scenario_nav = X_nav[order]
        scenario_mask = nav_mask[order]

        scenario_y = y[order]
        scenario_folds = folds[order]
        scenario_times = timestamps[order]
        scenario_source = source_indices[order]

        if len(np.unique(scenario_y)) != 1:
            raise ValueError(
                f"{scenario}: birden fazla sınıf bulundu."
            )

        if len(np.unique(scenario_folds)) != 1:
            raise ValueError(
                f"{scenario}: birden fazla fold bulundu."
            )

        gaps = (
            scenario_times.to_series()
            .diff()
            .dt.total_seconds()
            .to_numpy()
        )

        segment_start = 0

        for position in range(
            1, len(order) + 1
        ):

            is_boundary = (
                position == len(order)
                or gaps[position] > MAX_GAP_SECONDS
            )

            if not is_boundary:
                continue

            segment_end = position
            segment_length = segment_end - segment_start

            if segment_length >= WINDOW_SIZE:

                for start in range(
                    segment_start,
                    segment_end - WINDOW_SIZE + 1,
                    STRIDE
                ):

                    end = start + WINDOW_SIZE

                    windows_rf.append(
                        scenario_rf[start:end]
                    )

                    windows_nav.append(
                        scenario_nav[start:end]
                    )

                    windows_mask.append(
                        scenario_mask[start:end, None]
                    )

                    labels.append(
                        int(scenario_y[start])
                    )

                    window_groups.append(scenario)

                    window_folds.append(
                        int(scenario_folds[start])
                    )

                    current_times = scenario_times[
                        start:end
                    ]

                    record_times.append(
                        np.asarray(
                            [
                                value.isoformat()
                                for value in current_times
                            ],
                            dtype=str
                        )
                    )

                    window_times.append(
                        current_times[0].isoformat()
                    )

                    window_source_indices.append(
                        scenario_source[start:end]
                    )

            else:
                short_segment_count += 1

            if position < len(order):
                gap_split_count += 1

            segment_start = position

    if not windows_rf:
        raise ValueError("Hiç pencere üretilemedi.")

    X_rf_windows = np.stack(
        windows_rf
    ).astype(np.float32)

    X_nav_windows = np.stack(
        windows_nav
    ).astype(np.float32)

    nav_mask_windows = np.stack(
        windows_mask
    ).astype(np.float32)

    y_windows = np.asarray(
        labels,
        dtype=np.int64
    )

    group_windows = np.asarray(window_groups)
    fold_windows = np.asarray(
        window_folds,
        dtype=np.int64
    )

    time_windows = np.asarray(window_times)
    record_time_windows = np.stack(record_times)

    source_windows = np.stack(
        window_source_indices
    ).astype(np.int64)

    if X_rf_windows.shape[1:] != (5, 14):
        raise ValueError(
            f"RF pencere boyutu hatalı: {X_rf_windows.shape}"
        )

    if X_nav_windows.shape[1:] != (5, 13):
        raise ValueError(
            f"NAV pencere boyutu hatalı: {X_nav_windows.shape}"
        )

    if nav_mask_windows.shape[1:] != (5, 1):
        raise ValueError(
            f"NAV mask boyutu hatalı: {nav_mask_windows.shape}"
        )

    np.savez_compressed(
        OUTPUT_PATH,
        X_rf=X_rf_windows,
        X_nav=X_nav_windows,
        nav_mask=nav_mask_windows,
        y=y_windows,
        groups=group_windows,
        folds=fold_windows,
        timestamps=time_windows,
        window_record_timestamps=record_time_windows,
        source_record_indices=source_windows,
        rf_feature_names=data["rf_feature_names"],
        nav_feature_names=nav_feature_names,
        class_names=np.asarray(CLASS_NAMES),
        window_size=np.asarray(WINDOW_SIZE),
        stride=np.asarray(STRIDE),
        max_gap_seconds=np.asarray(MAX_GAP_SECONDS)
    )

    print("\n--- TRIFUSE V2 PENCERELERI ---")
    print("RF:", X_rf_windows.shape)
    print("NAV:", X_nav_windows.shape)
    print("NAV mask:", nav_mask_windows.shape)
    print("Etiket:", y_windows.shape)

    print("Senaryo sayısı:", len(np.unique(group_windows)))
    print("Fold sayısı:", len(np.unique(fold_windows)))

    print("Zaman boşluğu bölünmesi:", gap_split_count)
    print("Kısa segment:", short_segment_count)

    print(
        "NAV eksik değer:",
        np.isnan(X_nav_windows).sum()
    )

    print("\nSınıf dağılımı:")

    for class_id, count in zip(
        *np.unique(y_windows, return_counts=True)
    ):
        print(
            f"{CLASS_NAMES[class_id]}: {count}"
        )

    print("\nSenaryo başına pencere:")

    print(
        pd.Series(group_windows)
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nKaydedildi:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
