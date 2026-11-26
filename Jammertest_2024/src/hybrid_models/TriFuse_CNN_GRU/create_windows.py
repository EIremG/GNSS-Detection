from pathlib import Path
import os
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = Path(
    os.environ.get(
        "GNSS_DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "GNSS_ANA_DENEY_4FOLD.csv"
    )
)

OUTPUT_PATH = BASE_DIR / "trifuse_windows_5s_stride2.npz"
WINDOW_SIZE = 5
STRIDE = 2

EXCLUDED_COLUMNS = [
    "rawx_timestamp",
    "nav_timestamp",
    "final_label",
    "final_class",
    "label_source",
    "event_group",
    "cv_fold",
    "rawx_zip_no",
    "nav_zip_no",
    "span1_zip_no",
    "span2_zip_no",
]

df = pd.read_csv(DATA_PATH, dtype=str, encoding="utf-8-sig")

df["rawx_timestamp"] = pd.to_datetime(df["rawx_timestamp"])
df["cv_fold"] = df["cv_fold"].astype(int)

feature_columns = [
    col for col in df.columns
    if col not in EXCLUDED_COLUMNS
]

X = df[feature_columns].copy()

for col in X.columns:
    X[col] = pd.to_numeric(
        X[col].str.replace(",", ".", regex=False),
        errors="coerce"
    )

X = X.dropna(axis=1, how="all")
feature_columns = X.columns.tolist()

df[feature_columns] = X

windows = []
labels = []
groups = []
folds = []
start_times = []

for group_name, group in df.groupby("event_group", sort=False):

    group = group.sort_values("rawx_timestamp")

    group_labels = group["final_class"].unique()

    if len(group_labels) != 1:
        raise ValueError(
            f"{group_name} birden fazla sinif iceriyor!"
        )

    label = {
        "SPOOFING": 0,
        "JAMMING": 1
    }[group_labels[0]]

    fold_values = group["cv_fold"].unique()

    if len(fold_values) != 1:
        raise ValueError(
            f"{group_name} birden fazla fold iceriyor!"
        )

    fold = int(fold_values[0])

    values = group[feature_columns].to_numpy(dtype=np.float32)
    timestamps = group["rawx_timestamp"].to_numpy()

    for start in range(
        0,
        len(group) - WINDOW_SIZE + 1,
        STRIDE
    ):

        end = start + WINDOW_SIZE

        windows.append(values[start:end])
        labels.append(label)
        groups.append(group_name)
        folds.append(fold)
        start_times.append(str(timestamps[start]))

X_windows = np.stack(windows)

y_windows = np.array(labels, dtype=np.int64)
group_windows = np.array(groups)
fold_windows = np.array(folds, dtype=np.int64)
time_windows = np.array(start_times)

np.savez_compressed(
    OUTPUT_PATH,
    X=X_windows,
    y=y_windows,
    groups=group_windows,
    folds=fold_windows,
    timestamps=time_windows,
    feature_names=np.array(feature_columns)
)

print("\n--- PENCERE VERISI OLUSTURULDU ---")
print("X boyutu:", X_windows.shape)
print("y boyutu:", y_windows.shape)
print("Ozellik sayisi:", len(feature_columns))
print("Olay grubu sayisi:", len(np.unique(group_windows)))
print("Fold sayisi:", len(np.unique(fold_windows)))
print("Eksik deger sayisi:", np.isnan(X_windows).sum())

print("\nSinif dagilimi:")
print(pd.Series(y_windows).value_counts().rename(
    index={0: "SPOOFING", 1: "JAMMING"}
))

print("\nFold ve sinif dagilimi:")
summary = pd.DataFrame({
    "fold": fold_windows,
    "class": y_windows
})

print(
    summary.groupby(["fold", "class"])
    .size()
    .rename(index={0: "SPOOFING", 1: "JAMMING"})
)

print("\nKaydedilen dosya:")
print(OUTPUT_PATH)
