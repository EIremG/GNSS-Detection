import sys
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "00_Common"))

from data_loader import load_dataset
from preprocessing import preprocess_fold

X, y, groups, folds = load_dataset()

train = folds != 2
test = folds == 2

data = preprocess_fold(X.loc[train], X.loc[test])

model = RandomForestClassifier(
    n_estimators=500,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

model.fit(data["X_train_tree"], y.loc[train])

prob = model.predict_proba(data["X_test_tree"])[:, 1]
actual = y.loc[test].to_numpy()

spoof = prob[actual == 0]
jamming = prob[actual == 1]

print("\n--- FOLD 2 OLASILIK DAGILIMI ---")
print("Spoofing sayisi:", len(spoof))
print("Jamming sayisi:", len(jamming))

print("\nSpoofing olasiliklari:")
print(pd.Series(spoof).describe(percentiles=[.5, .9, .95, .99]).round(5))

print("\nJamming olasiliklari:")
print(pd.Series(jamming).describe(percentiles=[.5, .9, .95, .99]).round(5))

print("\nEn yuksek Spoofing olasiligi:", round(spoof.max(), 6))
print("En dusuk Jamming olasiligi:", round(jamming.min(), 6))

print("\nROC-AUC:", roc_auc_score(actual, prob))
print("PR-AUC:", average_precision_score(actual, prob))

print("\n--- OLASILIK ESIGI KONTROLU ---")
for threshold in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    pred = (prob >= threshold).astype(int)
    fp = ((pred == 1) & (actual == 0)).sum()
    fn = ((pred == 0) & (actual == 1)).sum()
    print(f"Esik {threshold:.1f} | FP: {fp:4d} | FN: {fn:4d}")

