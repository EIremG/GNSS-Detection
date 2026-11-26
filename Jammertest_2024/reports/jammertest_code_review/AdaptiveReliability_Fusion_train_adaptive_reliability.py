FILE: AdaptiveReliability_Fusion\train_adaptive_reliability.py
TOTAL LINES: 323

   1: import sys
   2: from pathlib import Path
   4: import numpy as np
   5: import pandas as pd
   7: from sklearn.model_selection import StratifiedGroupKFold
   8: from sklearn.metrics import (
  19: from adaptive_reliability_model import (
  21:     create_svm,
  30: BASE_DIR = Path(__file__).resolve().parent
  34: sys.path.insert(0, str(COMMON_DIR))
  36: from data_loader import load_dataset
  37: from preprocessing import preprocess_fold
  49: INNER_FOLDS = 3
  50: OUTER_FOLDS = 4
  56: X, y, groups, folds = load_dataset()
  60: groups = groups.to_numpy()
  61: folds = folds.to_numpy(dtype=int)
  66: print("Grup sayÄ±sÄ±:", len(np.unique(groups)))
  67: print("DÄ±ÅŸ fold sayÄ±sÄ±:", len(np.unique(folds)))
  79: # 5. DIÅ FOLD DÃ–NGÃœSÃœ
  82: for outer_fold in sorted(np.unique(folds)):
  85:     print(f"ADAPTIVE RELIABILITY - DIÅ FOLD {outer_fold}")
  88:     train_idx = np.where(folds != outer_fold)[0]
  89:     test_idx = np.where(folds == outer_fold)[0]
  93:     groups_train = groups[train_idx]
  95:     X_test = X[test_idx]
  96:     y_test = y[test_idx]
  99:     print("Test Ã¶rnekleri:", len(test_idx))
 106:     inner_cv = StratifiedGroupKFold(
 107:         n_splits=INNER_FOLDS,
 113:     svm_oof = np.zeros(len(y_train))
 118:         groups_train
 127:         if set(groups_train[inner_train_idx]) & set(groups_train[inner_val_idx]):
 134:         processed = preprocess_fold(
 140:         X_inner_val_tree = processed["X_test_tree"]
 143:         X_inner_val_scaled = processed["X_test_scaled"]
 145:         rf_model = create_random_forest()
 146:         svm_model = create_svm()
 148:         rf_model.fit(X_inner_train_tree, y_inner_train)
 149:         svm_model.fit(X_inner_train_scaled, y_inner_train)
 151:         rf_oof[inner_val_idx] = rf_model.predict_proba(
 155:         svm_oof[inner_val_idx] = svm_model.predict_proba(
 168:     svm_oof_pred = (svm_oof >= 0.5).astype(int)
 175:     svm_reliability = balanced_accuracy_score(
 177:         svm_oof_pred
 180:     total_reliability = rf_reliability + svm_reliability
 184:         svm_weight = 0.5
 187:         svm_weight = svm_reliability / total_reliability
 190:     print("SVM gÃ¼venilirliÄŸi:", svm_reliability)
 193:     print("SVM aÄŸÄ±rlÄ±ÄŸÄ±:", svm_weight)
 197:     # 8. DIÅ EÄÄ°TÄ°M VERÄ°SÄ°YLE MODELLERÄ° EÄÄ°T
 200:     processed = preprocess_fold(
 202:     X_test
 206:     X_test_tree = processed["X_test_tree"]
 209:     X_test_scaled = processed["X_test_scaled"]
 212:     svm_final = create_svm()
 214:     svm_final.fit(X_train_scaled, y_train)
 216:     rf_test_prob = rf_final.predict_proba(
 217:     X_test_tree
 220:     svm_test_prob = svm_final.predict_proba(
 221:     X_test_scaled
 230:         rf_test_prob,
 231:         svm_test_prob,
 233:         svm_weight
 244:         "Model": f"AdaptiveReliability Fold {outer_fold}",
 245:         "Accuracy": accuracy_score(y_test, fused_pred),
 246:         "Balanced Accuracy": balanced_accuracy_score(y_test, fused_pred),
 248:             y_test, fused_pred, zero_division=0
 251:             y_test, fused_pred, zero_division=0
 254:             y_test, fused_pred, zero_division=0
 256:         "ROC-AUC": roc_auc_score(y_test, fused_prob),
 257:         "PR-AUC": average_precision_score(y_test, fused_prob),
 259:         "SVM Weight": svm_weight
 264:     print("\nFold sonuÃ§larÄ±:")
 270:     print(confusion_matrix(y_test, fused_pred))
 277:     fold_predictions = pd.DataFrame({
 278:         "fold": outer_fold,
 279:         "true_label": y_test,
 280:         "rf_probability": rf_test_prob,
 281:         "svm_probability": svm_test_prob,
 286:     all_predictions.append(fold_predictions)
 288:     print(f"\nDÄ±ÅŸ fold {outer_fold} tamamlandÄ±.")
 295: results_df = pd.DataFrame(all_results)
 297: results_df.to_csv(
 298:     OUTPUT_DIR / "adaptive_reliability_results.csv",
 308: predictions_df.to_csv(
 309:     OUTPUT_DIR / "adaptive_reliability_predictions.csv",
 315: print("TÃœM DIÅ FOLD EÄÄ°TÄ°MLERÄ° TAMAMLANDI")
 320:     results_df.drop(columns=["Model"]).mean(numeric_only=True)
