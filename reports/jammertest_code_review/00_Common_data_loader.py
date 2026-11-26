FILE: 00_Common\data_loader.py
TOTAL LINES: 261

   2: from pathlib import Path
   3: import pandas as pd
   9: PROJECT_ROOT = Path(__file__).resolve().parents[2]
  11: DATA_PATH = (
  13:     / "01_Data"
  15:     / "GNSS_ANA_DENEY_4FOLD.csv"
  19: # MODELDE KULLANILMAYACAK SÜTUNLAR
  22: EXCLUDED_COLUMNS = [
  25:     "final_label",
  26:     "final_class",
  27:     "label_source",
  28:     "event_group",
  29:     "cv_fold",
  41: def load_dataset():
  44:     df = pd.read_csv(
  45:         DATA_PATH,
  52:     print("Sütun sayısı:", len(df.columns))
  84:     y = df["final_class"].map({
  91:             "Bilinmeyen veya eksik final_class etiketi bulundu."
  97:     # GRUP VE FOLD BİLGİLERİ
 100:     groups = df["event_group"].copy()
 102:     folds = pd.to_numeric(
 103:         df["cv_fold"],
 107:     if groups.isna().any():
 108:         raise ValueError("Eksik event_group bulundu.")
 110:     if folds.isna().any():
 111:         raise ValueError("Eksik cv_fold bulundu.")
 113:     folds = folds.astype(int)
 119:     print("\nEvent group zaman sıralaması:")
 121:     for group, data in df.groupby(
 122:         "event_group",
 127:             data["rawx_timestamp"]
 133:         nav_valid = data["nav_timestamp"].dropna()
 138:             group,
 159:                     "event_group"
 168:     feature_columns = [
 169:         column
 170:         for column in df.columns
 171:         if column not in EXCLUDED_COLUMNS
 174:     X = df[feature_columns].copy()
 180:     for column in X.columns:
 182:         X[column] = (
 183:             X[column]
 189:         X[column] = pd.to_numeric(
 190:             X[column],
 195:     empty_columns = X.columns[
 199:     if empty_columns:
 203:             empty_columns
 207:             columns=empty_columns
 230:         "Event group sayısı:",
 231:         groups.nunique()
 235:         "Fold dağılımı:"
 239:         folds.value_counts().sort_index()
 245:         groups,
 246:         folds
 254: if __name__ == "__main__":
 256:     X, y, groups, folds = load_dataset()
