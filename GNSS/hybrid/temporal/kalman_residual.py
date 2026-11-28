
import numpy as np
import pandas as pd


class KalmanResidualFeatures:
    """
    GNSS pseudorange residual özetleri için
    çok değişkenli olmayan, bağımsız skaler Kalman filtresi.

    Her özellik için ayrı bir filtre çalıştırılır.
    """

    def __init__(self, process_noise=1e-3, measurement_noise=1e-1):
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self.initialized = False

    def fit(self, X_train):
        """
        Başlangıç değerlerini yalnızca eğitim verisinden öğrenir.
        """

        X_train = np.asarray(X_train, dtype=float)

        self.medians_ = np.nanmedian(X_train, axis=0)

        # Tamamen eksik sütunlara karşı güvenlik.
        self.medians_ = np.where(
            np.isfinite(self.medians_),
            self.medians_,
            0.0
        )

        self.initialized = True
        return self

    def transform(self, X, groups):
        """
        Her event_group için ayrı filtreleme yapar.

        Çıktı:
        - Filtrelenmiş residual değerleri
        - Innovation değerleri
        """

        if not self.initialized:
            raise RuntimeError("Önce fit() çağrılmalıdır.")

        X = np.asarray(X, dtype=float)
        groups = np.asarray(groups)

        if X.ndim != 2:
            raise ValueError("X iki boyutlu olmalıdır.")

        if len(X) != len(groups):
            raise ValueError("X ve groups uzunlukları eşleşmiyor.")

        X = X.copy()

        # Eğitim medyanlarıyla eksik değerleri doldur.
        missing_rows, missing_cols = np.where(~np.isfinite(X))
        X[missing_rows, missing_cols] = self.medians_[missing_cols]

        filtered = np.zeros_like(X, dtype=float)
        innovations = np.zeros_like(X, dtype=float)

        for group in pd.unique(groups):

            indices = np.where(groups == group)[0]

            # Her grup için bağımsız Kalman durumu.
            state = X[indices[0]].copy()
            covariance = np.ones(X.shape[1], dtype=float)

            for index in indices:

                measurement = X[index]

                # Tahmin aşaması.
                predicted_state = state
                predicted_covariance = (
                    covariance + self.process_noise
                )

                # Innovation: ölçüm - tahmin.
                innovation = measurement - predicted_state

                # Kalman kazancı.
                kalman_gain = (
                    predicted_covariance
                    / (
                        predicted_covariance
                        + self.measurement_noise
                    )
                )

                # Güncelleme aşaması.
                state = (
                    predicted_state
                    + kalman_gain * innovation
                )

                covariance = (
                    (1 - kalman_gain)
                    * predicted_covariance
                )

                filtered[index] = state
                innovations[index] = innovation

        filtered_names = [
            f"kalman_filtered_{i}"
            for i in range(X.shape[1])
        ]

        innovation_names = [
            f"kalman_innovation_{i}"
            for i in range(X.shape[1])
        ]

        result = np.concatenate(
            [filtered, innovations],
            axis=1
        )

        return pd.DataFrame(
            result,
            columns=filtered_names + innovation_names
        )
