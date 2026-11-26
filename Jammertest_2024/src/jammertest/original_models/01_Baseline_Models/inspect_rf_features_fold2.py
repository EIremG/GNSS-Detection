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

importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

top_features = importance.head(15).index

print("\n--- FOLD 2 EN ONEMLI 15 OZELLIK ---")
print(importance.head(15).round(5))

print("\n--- TEST VERISINDE SINIFLARA GORE DEGERLER ---")

test_data = X.loc[test].copy()
test_data["class"] = y.loc[test].map({
    0: "SPOOFING",
    1: "JAMMING"
})

for feature in top_features:
    print(f"\n{feature}")
    print(
        test_data.groupby("class")[feature]
        .agg(["count", "mean", "median", "std", "min", "max"])
        .round(4)
    )

print("\n--- OLAY GRUBU VE SINIF KONTROLU ---")
print(
    pd.DataFrame({
        "event_group": groups.loc[test],
        "class": y.loc[test]
    })
    .groupby(["event_group", "class"])
    .size()
    .to_string()
)
