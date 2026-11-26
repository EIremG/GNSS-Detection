from pathlib import Path
import numpy as np
import pandas as pd

from src.jammertest.common.data_loader import load_dataset

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "trifuse_jammertest_group_B_windows_5s_stride2.npz"

WINDOW_SIZE = 5
STRIDE = 2
MAX_GAP_SECONDS = 2.0

CLASS_NAMES = ["JAMMING", "SPOOFING", "JAMMING+SPOOFING"]


def main():
    data = load_dataset(feature_group="B")

    X = np.asarray(data["X"], dtype=np.float32)
    y = np.asarray(data["y"], dtype=np.int64)
    groups = np.asarray(data["groups"]).astype(str)
    folds = np.asarray(data["folds"], dtype=np.int64)
    metadata = data["metadata"].copy().reset_index(drop=True)
    feature_names = np.asarray(data["feature_names"])

    metadata["real_time"] = pd.to_datetime(
        metadata["real_time"], errors="coerce"
    )

    if X.shape[1] != 14:
        raise ValueError(f"14 özellik bekleniyordu, bulunan: {X.shape[1]}")

    if metadata["real_time"].isna().any():
        raise ValueError("real_time alanında geçersiz zaman damgası var.")

    windows = []
    labels = []
    window_groups = []
    window_folds = []
    start_times = []
    record_times = []
    source_indices = []

    gap_split_count = 0
    short_segment_count = 0

    for scenario in pd.unique(groups):
        row_indices = np.flatnonzero(groups == scenario)

        order = metadata.iloc[row_indices].sort_values(
            ["real_time", "source_record_index"],
            kind="stable"
        ).index.to_numpy()

        scenario_X = X[order]
        scenario_y = y[order]
        scenario_folds = folds[order]
        scenario_meta = metadata.iloc[order].reset_index(drop=True)

        if len(np.unique(scenario_y)) != 1:
            raise ValueError(f"{scenario}: birden fazla sınıf bulundu.")

        if len(np.unique(scenario_folds)) != 1:
            raise ValueError(f"{scenario}: birden fazla LOSO fold bulundu.")

        times = scenario_meta["real_time"]
        gaps = times.diff().dt.total_seconds().to_numpy()

        segment_start = 0

        for position in range(1, len(scenario_meta) + 1):
            is_boundary = (
                position == len(scenario_meta)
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

                    windows.append(scenario_X[start:end])
                    labels.append(int(scenario_y[start]))
                    window_groups.append(scenario)
                    window_folds.append(int(scenario_folds[start]))

                    window_time_values = scenario_meta.loc[
                        start:end - 1, "real_time"
                    ]

                    record_times.append(
                        np.asarray(
                            [value.isoformat() for value in window_time_values],
                            dtype=str
                        )
                    )

                    start_times.append(
                        window_time_values.iloc[0].isoformat()
                    )

                    source_indices.append(
                        scenario_meta.loc[
                            start:end - 1, "source_record_index"
                        ].to_numpy(dtype=np.int64)
                    )
            else:
                short_segment_count += 1

            if position < len(scenario_meta):
                gap_split_count += 1

            segment_start = position

    if not windows:
        raise ValueError("Hiç pencere üretilemedi.")

    X_windows = np.stack(windows).astype(np.float32)
    y_windows = np.asarray(labels, dtype=np.int64)
    group_windows = np.asarray(window_groups)
    fold_windows = np.asarray(window_folds, dtype=np.int64)
    time_windows = np.asarray(start_times)
    record_time_windows = np.stack(record_times)
    source_indices = np.stack(source_indices)

    if X_windows.shape[1:] != (WINDOW_SIZE, 14):
        raise ValueError(f"Beklenmeyen pencere boyutu: {X_windows.shape}")

    if record_time_windows.shape != (len(X_windows), WINDOW_SIZE):
        raise ValueError("Pencere zaman damgası boyutu hatalı.")

    if not np.isfinite(X_windows).all():
        raise ValueError("Pencere verisinde NaN veya sonsuz değer var.")

    np.savez_compressed(
        OUTPUT_PATH,
        X=X_windows,
        y=y_windows,
        groups=group_windows,
        folds=fold_windows,
        timestamps=time_windows,
        window_record_timestamps=record_time_windows,
        source_record_indices=source_indices,
        feature_names=feature_names,
        class_names=np.asarray(CLASS_NAMES),
        window_size=np.asarray(WINDOW_SIZE),
        stride=np.asarray(STRIDE),
        max_gap_seconds=np.asarray(MAX_GAP_SECONDS)
    )

    print("\n--- JAMMERTEST TRIFUSE PENCERELERI ---")
    print("X:", X_windows.shape)
    print("y:", y_windows.shape)
    print("Pencere zamanlari:", record_time_windows.shape)
    print("Özellik sayısı:", len(feature_names))
    print("Senaryo sayısı:", len(np.unique(group_windows)))
    print("Fold sayısı:", len(np.unique(fold_windows)))
    print("Zaman boşluğu nedeniyle bölünen noktalar:", gap_split_count)
    print("Beş kayıttan kısa segmentler:", short_segment_count)
    print("NaN/Inf:", np.isnan(X_windows).sum(), np.isinf(X_windows).sum())

    print("\nSınıf dağılımı:")
    for class_id, count in zip(*np.unique(y_windows, return_counts=True)):
        print(f"{CLASS_NAMES[class_id]}: {count}")

    print("\nSenaryo başına pencere:")
    print(
        pd.Series(group_windows)
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nİlk pencerenin beş zaman damgası:")
    print(record_time_windows[0])

    print("\nKaydedildi:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
