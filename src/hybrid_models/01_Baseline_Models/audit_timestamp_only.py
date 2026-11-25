import os
from pathlib import Path
import pandas as pd

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = Path(
    os.environ.get(
        "GNSS_DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "GNSS_ANA_DENEY_4FOLD.csv"
    )
)

df = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

timestamp = pd.to_datetime(df["rawx_timestamp"])

# Saati gece yarısından itibaren saniyeye dönüştür.
X_time = (
    timestamp.dt.hour * 3600
    + timestamp.dt.minute * 60
    + timestamp.dt.second
).to_frame("time_seconds")

y = df["final_class"].map({
    "SPOOFING": 0,
    "JAMMING": 1
})

folds = df["cv_fold"].astype(int)

results = []

for fold in sorted(folds.unique()):
    train_idx = folds != fold
    test_idx = folds == fold

    model = DecisionTreeClassifier(
        max_depth=1,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_time.loc[train_idx], y.loc[train_idx])

    predictions = model.predict(X_time.loc[test_idx])
    probabilities = model.predict_proba(X_time.loc[test_idx])[:, 1]

    results.append({
        "fold": fold,
        "accuracy": accuracy_score(y[test_idx], predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y[test_idx], predictions
        ),
        "jamming_f1": f1_score(
            y[test_idx], predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y[test_idx], probabilities
        )
    })

result = pd.DataFrame(results)

print("\n--- YALNIZCA ZAMAN DAMGASI ILE SINIFLANDIRMA ---")
print(result.to_string(index=False))

print("\n--- FOLD ORTALAMASI ---")
print(result.mean(numeric_only=True).to_string())
