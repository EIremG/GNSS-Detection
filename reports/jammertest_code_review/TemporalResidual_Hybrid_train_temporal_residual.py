FILE: TemporalResidual_Hybrid\train_temporal_residual.py
TOTAL LINES: 876

   2: from pathlib import Path
   3: import sys
   4: import random
   6: import numpy as np
   7: import pandas as pd
   8: import torch
   9: import torch.nn as nn
  11: from torch.utils.data import TensorDataset, DataLoader
  13: from sklearn.preprocessing import StandardScaler
  14: from sklearn.metrics import (
  29: BASE_DIR = Path(__file__).resolve().parent
  32: sys.path.insert(0, str(COMMON_DIR))
  34: from data_loader import load_dataset, DATA_PATH
  36: from kalman_residual import KalmanResidualFeatures
  37: from temporal_model import TemporalResidualHybrid
  38: from lightgbm_head import LightGBMHead
  47: SEQUENCE_LENGTH = 5
  50: EPOCHS = 20
  51: BATCH_SIZE = 64
  56: RESIDUAL_COLUMNS = [
  71: def set_seed(seed=42):
  79: # KALMAN Ã–ZELLÄ°KLERÄ°NÄ° OLUÅTUR
  82: def create_kalman_features(
  84:     groups,
  89:     print("\nKalman Ã¶zellikleri hazÄ±rlanÄ±yor...")
  91:     missing_columns = [
  92:         col for col in RESIDUAL_COLUMNS
  93:         if col not in X.columns
  96:     if missing_columns:
  98:             f"Residual sÃ¼tunlarÄ± bulunamadÄ±: {missing_columns}"
 101:     # YalnÄ±zca eÄŸitim satÄ±rlarÄ±ndan Kalman medyanlarÄ±nÄ± Ã¶ÄŸren.
 102:     kalman = KalmanResidualFeatures()
 104:     kalman.fit(
 105:         X.iloc[train_row_indices][RESIDUAL_COLUMNS].to_numpy(
 110:     # Her event_group kendi iÃ§inde RAWX zamanÄ±na gÃ¶re sÄ±ralanÄ±r.
 111:     order_table = pd.DataFrame({
 113:         "group": groups.to_numpy(),
 118:         ["group", "timestamp"],
 128:     ][RESIDUAL_COLUMNS].to_numpy(dtype=float)
 130:     ordered_groups = groups.iloc[
 135:     ordered_kalman = kalman.transform(
 137:         ordered_groups
 141:     kalman_features = np.zeros(
 142:         (len(X), ordered_kalman.shape[1]),
 146:     kalman_features[ordered_indices] = ordered_kalman
 149:         "Kalman Ã¶zellik sayÄ±sÄ±:",
 150:         kalman_features.shape[1]
 153:     return kalman_features
 160: def prepare_features(
 162:     kalman_features,
 190:         [original, kalman_features],
 204:         "Toplam model giriÅŸ Ã¶zelliÄŸi:",
 215: def create_windows(
 216:     features,
 218:     groups,
 219:     folds,
 225:     order_table = pd.DataFrame({
 226:         "row_index": np.arange(len(features)),
 227:         "group": groups.to_numpy(),
 232:         ["group", "timestamp"],
 242:     group_windows = []
 243:     fold_windows = []
 245:     ordered_groups = groups.to_numpy()
 247:     ordered_folds = folds.to_numpy()
 249:     unique_groups = pd.unique(
 250:         ordered_groups[ordered_indices]
 253:     for group in unique_groups:
 256:             ordered_groups[ordered_indices] == group
 259:         if len(indices) < SEQUENCE_LENGTH:
 262:         group_labels = np.unique(
 266:         group_folds = np.unique(
 267:             ordered_folds[indices]
 270:         if len(group_labels) != 1:
 272:                 f"{group} grubunda birden fazla sÄ±nÄ±f var."
 275:         if len(group_folds) != 1:
 277:                 f"{group} grubu birden fazla fold iÃ§inde."
 282:             len(indices) - SEQUENCE_LENGTH + 1,
 287:                 start:start + SEQUENCE_LENGTH
 291:                 features[window_indices]
 298:             group_windows.append(group)
 300:             fold_windows.append(
 301:                 ordered_folds[window_indices[0]]
 314:     group_windows = np.asarray(
 315:         group_windows
 318:     fold_windows = np.asarray(
 319:         fold_windows,
 337:         group_windows,
 338:         fold_windows
 346: def train_temporal_model(
 349:     input_features,
 350:     fold
 354:         f"\nFold {fold}: Temporal model eÄŸitiliyor..."
 357:     model = TemporalResidualHybrid(
 358:         input_features=input_features
 361:     classifier = nn.Linear(
 376:     dataset = TensorDataset(
 381:     loader = DataLoader(
 382:         dataset,
 383:         batch_size=BATCH_SIZE,
 401:     criterion = nn.BCEWithLogitsLoss(
 406:         list(model.parameters())
 407:         + list(classifier.parameters()),
 412:     for epoch in range(EPOCHS):
 414:         model.train()
 415:         classifier.train()
 417:         total_loss = 0.0
 419:         for batch_X, batch_y in loader:
 421:             batch_X = batch_X.to(DEVICE)
 422:             batch_y = batch_y.to(DEVICE)
 426:             representations = model(batch_X)
 428:             logits = classifier(
 432:             loss = criterion(
 434:                 batch_y
 437:             loss.backward()
 441:             total_loss += loss.item()
 443:         average_loss = (
 444:             total_loss / max(len(loader), 1)
 448:             f"Fold {fold} | "
 449:             f"Epoch {epoch + 1}/{EPOCHS} | "
 450:             f"Loss: {average_loss:.5f}"
 454:     # Ã¶zellik Ã§Ä±karÄ±mÄ± iÃ§in model kullanÄ±lacak.
 455:     model.eval()
 457:     classifier.eval()
 459:     return model
 466: def extract_representations(
 467:     model,
 471:     model.eval()
 485:             BATCH_SIZE
 488:             batch = tensor[
 489:                 start:start + BATCH_SIZE
 492:             output = model(batch)
 508: def main():
 517:     X, y, groups, folds = load_dataset()
 520:     timestamp_df = pd.read_csv(
 521:         DATA_PATH,
 537:     # 3. Fold bilgilerini doÄŸrula.
 538:     unique_folds = sorted(
 539:         folds.unique()
 542:     if unique_folds != [1, 2, 3, 4]:
 544:             f"Beklenmeyen fold deÄŸerleri: {unique_folds}"
 547:     # Her event_group yalnÄ±zca tek fold'da olmalÄ±.
 548:     group_fold_counts = pd.DataFrame({
 549:         "group": groups,
 550:         "fold": folds
 551:     }).groupby("group")["fold"].nunique()
 553:     if (group_fold_counts > 1).any():
 555:             "Bir event_group birden fazla fold iÃ§inde!"
 558:     # 4. Her dÄ±ÅŸ fold iÃ§in ayrÄ± deney.
 562:     for fold in unique_folds:
 565:         print(f"OUTER FOLD {fold}")
 569:             folds.to_numpy() != fold
 572:         test_row_indices = np.where(
 573:             folds.to_numpy() == fold
 576:         # Kalman parametreleri sadece eÄŸitim verisiyle fit edilir.
 577:         kalman_features = create_kalman_features(
 579:             groups,
 586:         features = prepare_features(
 588:             kalman_features,
 596:             window_groups,
 597:             window_folds
 599:             features,
 601:             groups,
 602:             folds,
 607:             window_folds != fold
 610:         test_mask = (
 611:             window_folds == fold
 617:         X_test = X_windows[test_mask]
 618:         y_test = y_windows[test_mask]
 620:         train_groups = window_groups[train_mask]
 621:         test_groups = window_groups[test_mask]
 624:         overlap = set(train_groups).intersection(
 625:             set(test_groups)
 630:                 f"Train-test grup sÄ±zÄ±ntÄ±sÄ±: {overlap}"
 634:         print("Test pencere sayÄ±sÄ±:", len(X_test))
 642:             "Test sÄ±nÄ±f daÄŸÄ±lÄ±mÄ±:",
 643:             np.bincount(y_test, minlength=2)
 648:                 "EÄŸitim fold'unda iki sÄ±nÄ±f da bulunmalÄ±."
 651:         if len(np.unique(y_test)) < 2:
 653:                 "Test fold'unda iki sÄ±nÄ±f da bulunmalÄ±."
 657:         # 61 orijinal + 8 Kalman = 69
 658:         input_features = X_train.shape[2]
 661:         temporal_model = train_temporal_model(
 664:             input_features,
 665:             fold
 670:             temporal_model,
 674:         test_representations = extract_representations(
 675:             temporal_model,
 676:             X_test
 695:             test_representations
 704:             y_test,
 709:             y_test,
 714:             y_test,
 720:             y_test,
 726:             y_test,
 732:             y_test,
 737:             y_test,
 742:             y_test,
 744:             labels=[0, 1]
 747:         print("\nFOLD SONUÃ‡LARI")
 764:         # 9. Fold sonuÃ§larÄ±nÄ± kaydet.
 766:             "fold": fold,
 768:             "test_windows": len(X_test),
 784:         fold_predictions = pd.DataFrame({
 785:             "fold": fold,
 786:             "event_group": test_groups,
 787:             "y_true": y_test,
 793:             fold_predictions
 796:         # 10. Model aÄŸÄ±rlÄ±klarÄ±nÄ± kaydet.
 798:             temporal_model.state_dict(),
 799:             RESULTS_DIR / f"temporal_model_fold_{fold}.pth"
 803:             f"\nFold {fold} tamamlandÄ±."
 807:     # TÃœM FOLD SONUÃ‡LARI
 810:     results_df = pd.DataFrame(
 819:     results_path = (
 821:         / "temporal_residual_results.csv"
 824:     predictions_path = (
 826:         / "temporal_residual_predictions.csv"
 829:     results_df.to_csv(
 830:         results_path,
 835:     predictions_df.to_csv(
 836:         predictions_path,
 842:     print("DÃ–RT FOLD TAMAMLANDI")
 845:     print("\nFold sonuÃ§larÄ±:")
 848:     metric_columns = [
 858:     print("\nFold ortalamalarÄ±:")
 860:         results_df[metric_columns].mean()
 864:     print(results_path)
 865:     print(predictions_path)
 874: if __name__ == "__main__":
