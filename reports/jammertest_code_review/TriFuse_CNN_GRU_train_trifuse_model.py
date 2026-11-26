FILE: TriFuse_CNN_GRU\train_trifuse_model.py
TOTAL LINES: 668

   2: import random
   3: from pathlib import Path
   5: import numpy as np
   6: import torch
   7: import torch.nn as nn
   9: from torch.utils.data import DataLoader, TensorDataset
  11: from sklearn.impute import SimpleImputer
  12: from sklearn.model_selection import StratifiedGroupKFold
  13: from sklearn.preprocessing import StandardScaler
  14: from sklearn.metrics import (
  25: from xgboost import XGBClassifier
  27: from trifuse_model import TriFuseCNNGRU
  35: EPOCHS = 60
  36: BATCH_SIZE = 64
  39: INNER_FOLDS = 3
  43: BASE_DIR = Path(__file__).resolve().parent
  45: DATA_PATH = BASE_DIR / "trifuse_windows_5s_stride2.npz"
  55: def set_seed(seed):
  68: data = np.load(DATA_PATH, allow_pickle=True)
  70: X = data["X"].astype(np.float32)
  71: y = data["y"].astype(np.int64)
  72: groups = data["groups"]
  73: folds = data["folds"]
  75: FEATURE_COUNT = X.shape[2]
  83: print("Ã–zellik sayÄ±sÄ±:", FEATURE_COUNT)
  85: print("Grup sayÄ±sÄ±:", len(np.unique(groups)))
  90: # 4. SINIFLANDIRMA MODELÄ°
  93: class TriFuseClassifier(nn.Module):
 100:             input_features=FEATURE_COUNT,
 107:         self.classifier = nn.Sequential(
 118:         return self.classifier(representation)
 121: print("\nModel sÄ±nÄ±fÄ± baÅŸarÄ±yla tanÄ±mlandÄ±.")
 128: def preprocess_data(X_train, X_other):
 130:     n_features = X_train.shape[2]
 132:     train_2d = X_train.reshape(-1, n_features)
 133:     other_2d = X_other.reshape(-1, n_features)
 146:         -1, TIME_STEPS, n_features
 150:         -1, TIME_STEPS, n_features
 158: # 6. SABÄ°T EPOCH Ä°LE EÄÄ°TÄ°M FONKSÄ°YONU
 161: def train_neural_model(
 165:     model_save_path,
 166:     epochs=30
 171:     train_dataset = TensorDataset(
 176:     train_loader = DataLoader(
 177:         train_dataset,
 178:         batch_size=BATCH_SIZE,
 182:     class_counts = np.bincount(
 187:     class_weights = (
 189:         (2.0 * np.maximum(class_counts, 1))
 193:         class_weights,
 197:     model = TriFuseClassifier().to(DEVICE)
 199:     criterion = nn.CrossEntropyLoss(
 204:         model.parameters(),
 209:     for epoch in range(epochs):
 211:         model.train()
 213:         total_loss = 0.0
 215:         for batch_X, batch_y in train_loader:
 217:             batch_X = batch_X.to(DEVICE)
 218:             batch_y = batch_y.to(DEVICE)
 222:             outputs = model(batch_X)
 224:             loss = criterion(outputs, batch_y)
 226:             loss.backward()
 229:                 model.parameters(),
 235:             total_loss += loss.item()
 237:         average_loss = total_loss / len(train_loader)
 240:             f"Epoch {epoch + 1:02d}/{epochs} | "
 241:             f"Train Loss: {average_loss:.4f}"
 245:         model.state_dict(),
 246:         model_save_path
 249:     model.eval()
 251:     return model
 257: def extract_probabilities(model, X_data):
 259:     dataset = TensorDataset(
 260:         torch.tensor(X_data, dtype=torch.float32)
 263:     loader = DataLoader(
 264:         dataset,
 265:         batch_size=BATCH_SIZE,
 271:     model.eval()
 275:         for (batch_X,) in loader:
 277:             batch_X = batch_X.to(DEVICE)
 279:             logits = model(batch_X)
 301: def create_oof_and_test_probabilities(
 304:     groups_outer_train,
 305:     X_outer_test,
 306:     outer_fold
 312:     n_test = len(X_outer_test)
 320:     # DÄ±ÅŸ test Ã¶rnekleri iÃ§in 3 tekrar x 3 iÃ§ model
 321:     test_probabilities = []
 326:             f"\nDÄ±ÅŸ fold {outer_fold} | "
 330:         splitter = StratifiedGroupKFold(
 331:             n_splits=INNER_FOLDS,
 333:             random_state=SEED + outer_fold * 100 + repeat
 338:         for inner_fold, (train_idx, val_idx) in enumerate(
 342:                 groups_outer_train
 347:             print(f"  Ä°Ã§ fold {inner_fold}/{INNER_FOLDS}")
 350:             train_groups = set(
 351:                 groups_outer_train[train_idx]
 354:             val_groups = set(
 355:                 groups_outer_train[val_idx]
 358:             assert train_groups.isdisjoint(val_groups)
 361:             X_inner_train, X_inner_val, preprocess_imputer, preprocess_scaler = preprocess_data(
 366:             # DÄ±ÅŸ test verisini de aynÄ± iÃ§ eÄŸitim
 368:             n_features = X_outer_train.shape[2]
 370:             test_2d = X_outer_test.reshape(
 371:                 -1, n_features
 374:             test_imputed = preprocess_imputer.transform(
 375:                 test_2d
 378:             test_scaled = preprocess_scaler.transform(
 379:                 test_imputed
 381:                 -1, TIME_STEPS, n_features
 384:             # Modeli eÄŸit
 385:             model_path = (
 387:                 f"temp_f{outer_fold}_r{repeat}_i{inner_fold}.pt"
 390:             model = train_neural_model(
 395:                     + outer_fold * 1000
 397:                     + inner_fold
 399:                 model_save_path=model_path,
 400:                 epochs=30
 405:                 model,
 412:             # DÄ±ÅŸ test tahmini
 413:             test_probs = extract_probabilities(
 414:                 model,
 415:                 test_scaled
 418:             test_probabilities.append(test_probs)
 420:             del model
 422:             if model_path.exists():
 423:                 model_path.unlink()
 429:     test_probabilities = np.column_stack(
 430:         test_probabilities
 434:     print("Test tahmin boyutu:", test_probabilities.shape)
 436:     return oof_probabilities, test_probabilities
 440: # 9. MODEL DEÄERLENDÄ°RME
 443: def evaluate_model(y_true, probabilities, model_name):
 448:         "Model": model_name,
 470:     print(f"\n{model_name}")
 475:         if metric != "Model":
 485: # 10. DIÅ FOLD DÃ–NGÃœSÃœ
 491: for outer_fold in sorted(np.unique(folds)):
 494:     print(f"DIÅ FOLD {outer_fold} BAÅLIYOR")
 497:     set_seed(SEED + int(outer_fold))
 499:     train_mask = folds != outer_fold
 500:     test_mask = folds == outer_fold
 504:     groups_outer_train = groups[train_mask]
 506:     X_outer_test = X[test_mask]
 507:     y_outer_test = y[test_mask]
 509:     # A. OOF ve dÄ±ÅŸ test tahminlerini Ã¼ret
 510:     oof_probabilities, test_probabilities = (
 511:         create_oof_and_test_probabilities(
 514:             groups_outer_train,
 515:             X_outer_test,
 516:             outer_fold
 520:     # B. OOF tahminlerini XGBoost eÄŸitimine hazÄ±rla
 523:     # C. XGBoost eÄŸitimi
 524:     xgb_model = XGBClassifier(
 531:         eval_metric="logloss",
 536:         random_state=SEED + outer_fold,
 540:     xgb_model.fit(oof_mean, y_outer_train)
 542:     # D. Her iÃ§ modelin test tahminini XGBoost'tan geÃ§ir
 543:     neural_test_probabilities = test_probabilities.mean(axis=1)
 545:     hybrid_test_probabilities = xgb_model.predict_proba(
 546:     neural_test_probabilities.reshape(-1, 1)
 549:     # E. Sinir aÄŸÄ± test olasÄ±lÄ±klarÄ±nÄ±n ortalamasÄ±
 550:     neural_test_probabilities = np.mean(
 551:         test_probabilities,
 556:     neural_results = evaluate_model(
 557:         y_outer_test,
 558:         neural_test_probabilities,
 559:         f"TriFuse Neural Fold {outer_fold}"
 562:     # G. Hibrit model deÄŸerlendirmesi
 563:     hybrid_results = evaluate_model(
 564:         y_outer_test,
 565:         hybrid_test_probabilities,
 566:         f"TriFuse + XGBoost Fold {outer_fold}"
 575:     fold_predictions = np.column_stack([
 576:         y_outer_test,
 577:         neural_test_probabilities,
 578:         hybrid_test_probabilities
 582:         OUTPUT_DIR / f"predictions_fold_{outer_fold}.csv",
 583:         fold_predictions,
 586:             "true_label,"
 594:     neural_predicted = (neural_test_probabilities >= 0.5).astype(int)
 595:     hybrid_predicted = (hybrid_test_probabilities >= 0.5).astype(int)
 597:     prediction_classes = np.column_stack([
 603:         OUTPUT_DIR / f"prediction_classes_fold_{outer_fold}.csv",
 604:         prediction_classes,
 611:     xgb_model.save_model(
 612:         OUTPUT_DIR / f"xgboost_fold_{outer_fold}.json"
 615:     print(f"\nDÄ±ÅŸ fold {outer_fold} tamamlandÄ±.")
 622: import pandas as pd
 624: results_df = pd.DataFrame(all_results)
 626: results_path = OUTPUT_DIR / "trifuse_results.csv"
 628: results_df.to_csv(
 629:     results_path,
 633: # Fold bazÄ±nda kaydedilen tahmin dosyalarÄ± zaten mevcut.
 638: print("TÃœM DIÅ FOLD EÄÄ°TÄ°MLERÄ° TAMAMLANDI")
 643: print("\nSonuÃ§ dosyasÄ±:", results_path)
 650: import pandas as pd
 652: results_df = pd.DataFrame(all_results)
 654: results_path = OUTPUT_DIR / "trifuse_results.csv"
 656: results_df.to_csv(
 657:     results_path,
 663: print("TÃœM DIÅ FOLD EÄÄ°TÄ°MLERÄ° TAMAMLANDI")
 668: print("\nSonuÃ§ dosyasÄ±:", results_path)
