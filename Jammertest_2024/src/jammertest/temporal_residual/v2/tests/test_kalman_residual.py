import numpy as np
import pandas as pd

from src.jammertest.temporal_residual.v2.kalman_residual import (
    KalmanResidualFeatures
)

X = np.arange(56, dtype=float).reshape(4, 14)
groups = ["scenario_A"] * 4

timestamps = pd.to_datetime([
    "2026-01-01 00:00:00",
    "2026-01-01 00:00:00",
    "2026-01-01 00:00:01",
    "2026-01-01 00:00:05"
])

source_order = [0, 1, 2, 3]

kalman = KalmanResidualFeatures()
kalman.fit(X[:3])

result = kalman.transform(
    X,
    groups,
    timestamps,
    source_order
)

assert result.shape == (4, 28), f"Beklenmeyen boyut: {result.shape}"
assert np.isfinite(result.to_numpy()).all(), "NaN veya Inf bulundu."
assert np.allclose(
    result.iloc[3, :14].to_numpy(),
    X[3]
), "Büyük zaman boşluğunda filtre sıfırlanmadı."

print("TEST BASARILI")
print("Girdi boyutu:", X.shape)
print("Cikti boyutu:", result.shape)
print("Ayni zaman damgali kayitlar korundu:", len(result) == 4)
print("Buyuk zaman boslugunda filtre sifirlandi: Evet")
print("NaN/Inf kontrolu: Temiz")
