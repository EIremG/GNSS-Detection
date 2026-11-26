FILE: TemporalResidual_Hybrid\kalman_residual.py
TOTAL LINES: 130

   2: import numpy as np
   3: import pandas as pd
   6: class KalmanResidualFeatures:
   9:     Ã§ok deÄŸiÅŸkenli olmayan, baÄŸÄ±msÄ±z skaler Kalman filtresi.
  38:     def transform(self, X, groups):
  40:         Her event_group iÃ§in ayrÄ± filtreleme yapar.
  51:         groups = np.asarray(groups)
  56:         if len(X) != len(groups):
  57:             raise ValueError("X ve groups uzunluklarÄ± eÅŸleÅŸmiyor.")
  68:         for group in pd.unique(groups):
  70:             indices = np.where(groups == group)[0]
  72:             # Her grup iÃ§in baÄŸÄ±msÄ±z Kalman durumu.
  89:                 # Kalman kazancÄ±.
  90:                 kalman_gain = (
 101:                     + kalman_gain * innovation
 105:                     (1 - kalman_gain)
 113:             f"kalman_filtered_{i}"
 118:             f"kalman_innovation_{i}"
 127:         return pd.DataFrame(
 129:             columns=filtered_names + innovation_names
