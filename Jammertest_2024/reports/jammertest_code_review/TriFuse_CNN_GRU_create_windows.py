FILE: TriFuse_CNN_GRU\create_windows.py
TOTAL LINES: 150

   2: from pathlib import Path
   3: import numpy as np
   4: import pandas as pd
   6: PROJECT = Path(__file__).resolve().parents[2]
   8: DATA_PATH = (
   9:     PROJECT / "01_Data" / "Processed"
  10:     / "GNSS_ANA_DENEY_4FOLD.csv"
  13: OUTPUT_PATH = (
  14:     PROJECT / "05_Hybrid_Models"
  19: WINDOW_SIZE = 5
  22: EXCLUDED_COLUMNS = [
  25:     "final_label",
  26:     "final_class",
  27:     "label_source",
  28:     "event_group",
  29:     "cv_fold",
  36: df = pd.read_csv(DATA_PATH, dtype=str, encoding="utf-8-sig")
  39: df["cv_fold"] = df["cv_fold"].astype(int)
  41: feature_columns = [
  42:     col for col in df.columns
  43:     if col not in EXCLUDED_COLUMNS
  46: X = df[feature_columns].copy()
  48: for col in X.columns:
  55: feature_columns = X.columns.tolist()
  57: df[feature_columns] = X
  60: labels = []
  61: groups = []
  62: folds = []
  65: for group_name, group in df.groupby("event_group", sort=False):
  67:     group = group.sort_values("rawx_timestamp")
  69:     group_labels = group["final_class"].unique()
  71:     if len(group_labels) != 1:
  73:             f"{group_name} birden fazla sinif iceriyor!"
  76:     label = {
  79:     }[group_labels[0]]
  81:     fold_values = group["cv_fold"].unique()
  83:     if len(fold_values) != 1:
  85:             f"{group_name} birden fazla fold iceriyor!"
  88:     fold = int(fold_values[0])
  90:     values = group[feature_columns].to_numpy(dtype=np.float32)
  91:     timestamps = group["rawx_timestamp"].to_numpy()
  95:         len(group) - WINDOW_SIZE + 1,
  99:         end = start + WINDOW_SIZE
 102:         labels.append(label)
 103:         groups.append(group_name)
 104:         folds.append(fold)
 109: y_windows = np.array(labels, dtype=np.int64)
 110: group_windows = np.array(groups)
 111: fold_windows = np.array(folds, dtype=np.int64)
 115:     OUTPUT_PATH,
 118:     groups=group_windows,
 119:     folds=fold_windows,
 121:     feature_names=np.array(feature_columns)
 127: print("Ozellik sayisi:", len(feature_columns))
 128: print("Olay grubu sayisi:", len(np.unique(group_windows)))
 129: print("Fold sayisi:", len(np.unique(fold_windows)))
 137: print("\nFold ve sinif dagilimi:")
 138: summary = pd.DataFrame({
 139:     "fold": fold_windows,
 140:     "class": y_windows
 144:     summary.groupby(["fold", "class"])
 150: print(OUTPUT_PATH)
