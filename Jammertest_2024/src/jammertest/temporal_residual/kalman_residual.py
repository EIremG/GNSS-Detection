import numpy as np
import pandas as pd


class KalmanResidualFeatures:
    """
    Group B MON-RF özellikleri için bağımsız skaler Kalman filtreleri.

    Her özellik için:
    - Kalman filtered
    - Kalman innovation

    Senaryo sınırlarında ve büyük zaman boşluklarında filtre sıfırlanır.
    """

    def __init__(
        self,
        process_noise=1e-3,
        measurement_noise=1e-1,
        max_gap_seconds=2.0
    ):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.max_gap_seconds = max_gap_seconds
        self.initialized = False

    def fit(self, X_train):
        X_train = np.asarray(X_train, dtype=float)

        if X_train.ndim != 2:
            raise ValueError("X_train iki boyutlu olmalıdır.")

        self.medians_ = np.nanmedian(X_train, axis=0)
        self.medians_ = np.where(
            np.isfinite(self.medians_),
            self.medians_,
            0.0
        )

        self.n_features_in_ = X_train.shape[1]
        self.initialized = True
        return self

    def transform(
        self,
        X,
        groups,
        timestamps,
        source_order=None
    ):
        if not self.initialized:
            raise RuntimeError("Önce fit() çağrılmalıdır.")

        X = np.asarray(X, dtype=float)
        groups = np.asarray(groups).astype(str)
        timestamps = pd.to_datetime(
            timestamps,
            errors="coerce"
        )

        if X.ndim != 2:
            raise ValueError("X iki boyutlu olmalıdır.")

        if X.shape[1] != self.n_features_in_:
            raise ValueError("Özellik sayısı fit verisiyle eşleşmiyor.")

        if len(X) != len(groups) or len(X) != len(timestamps):
            raise ValueError("X, groups ve timestamps uzunlukları eşleşmiyor.")

        if pd.isna(timestamps).any():
            raise ValueError("Geçersiz zaman damgası bulundu.")

        if source_order is None:
            source_order = np.arange(len(X))
        else:
            source_order = np.asarray(source_order)

        if len(source_order) != len(X):
            raise ValueError("source_order uzunluğu eşleşmiyor.")

        X = X.copy()

        missing_rows, missing_cols = np.where(~np.isfinite(X))
        X[missing_rows, missing_cols] = self.medians_[missing_cols]

        order_table = pd.DataFrame({
            "row": np.arange(len(X)),
            "group": groups,
            "timestamp": timestamps,
            "source_order": source_order
        })

        order_table = order_table.sort_values(
            ["group", "timestamp", "source_order"],
            kind="stable"
        )

        filtered = np.zeros_like(X, dtype=float)
        innovations = np.zeros_like(X, dtype=float)

        for group in pd.unique(order_table["group"]):
            group_rows = order_table.loc[
                order_table["group"] == group
            ]

            indices = group_rows["row"].to_numpy()
            group_times = group_rows["timestamp"].reset_index(drop=True)

            segment_start = 0

            for position in range(1, len(indices) + 1):
                boundary = position == len(indices)

                if not boundary:
                    gap = (
                        group_times.iloc[position]
                        - group_times.iloc[position - 1]
                    ).total_seconds()

                    boundary = gap > self.max_gap_seconds

                if not boundary:
                    continue

                segment_indices = indices[segment_start:position]

                if len(segment_indices) > 0:
                    state = X[segment_indices[0]].copy()
                    covariance = np.ones(
                        self.n_features_in_,
                        dtype=float
                    )

                    filtered[segment_indices[0]] = state
                    innovations[segment_indices[0]] = 0.0

                    for row_index in segment_indices[1:]:
                        measurement = X[row_index]

                        predicted_state = state
                        predicted_covariance = (
                            covariance + self.process_noise
                        )

                        innovation = measurement - predicted_state

                        kalman_gain = (
                            predicted_covariance
                            / (
                                predicted_covariance
                                + self.measurement_noise
                            )
                        )

                        state = (
                            predicted_state
                            + kalman_gain * innovation
                        )

                        covariance = (
                            (1.0 - kalman_gain)
                            * predicted_covariance
                        )

                        filtered[row_index] = state
                        innovations[row_index] = innovation

                segment_start = position

        filtered_names = [
            f"kalman_filtered_{i}"
            for i in range(self.n_features_in_)
        ]

        innovation_names = [
            f"kalman_innovation_{i}"
            for i in range(self.n_features_in_)
        ]

        result = np.concatenate(
            [filtered, innovations],
            axis=1
        )

        return pd.DataFrame(
            result,
            columns=filtered_names + innovation_names
        )
