import sys
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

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
pred = (prob >= 0.5).astype(int)

result = pd.DataFrame({
    "event_group": groups.loc[test].values,
    "actual": y.loc[test].values,
    "predicted": pred,
    "jamming_probability": prob
})

summary = result.groupby("event_group").agg(
    actual_class=("actual", "first"),
    sample_count=("actual", "size"),
    false_positive=("predicted", lambda x: ((x == 1) & (result.loc[x.index, "actual"] == 0)).sum()),
    mean_probability=("jamming_probability", "mean"),
    max_probability=("jamming_probability", "max"),
    min_probability=("jamming_probability", "min")
)

print(summary.round(4).to_string())
