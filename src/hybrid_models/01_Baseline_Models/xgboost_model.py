import sys
from pathlib import Path
import pandas as pd

from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score,
    confusion_matrix
)

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "00_Common"))

from data_loader import load_dataset
from preprocessing import preprocess_fold


def main():
    X, y, groups, folds = load_dataset()
    results = []
    importances = []

    for fold in sorted(folds.unique()):
        print(f"\nFOLD {fold} basliyor...")

        train = folds != fold
        test = folds == fold

        data = preprocess_fold(X.loc[train], X.loc[test])

        y_train = y.loc[train]
        y_test = y.loc[test]

        model = XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum(),
            random_state=42,
            n_jobs=-1
        )

        model.fit(data["X_train_tree"], y_train)

        pred = model.predict(data["X_test_tree"])
        prob = model.predict_proba(data["X_test_tree"])[:, 1]

        tn, fp, fn, tp = confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).ravel()

        results.append({
            "fold": int(fold),
            "accuracy": accuracy_score(y_test, pred),
            "balanced_accuracy": balanced_accuracy_score(y_test, pred),
            "jamming_precision": precision_score(y_test, pred, zero_division=0),
            "jamming_recall": recall_score(y_test, pred, zero_division=0),
            "jamming_f1": f1_score(y_test, pred, zero_division=0),
            "macro_f1": f1_score(y_test, pred, average="macro"),
            "pr_auc": average_precision_score(y_test, prob),
            "roc_auc": roc_auc_score(y_test, prob),
            "TN": tn, "FP": fp, "FN": fn, "TP": tp
        })

        importances.append(
            pd.Series(model.feature_importances_, index=X.columns)
        )

        print(
            f"JAMMING Recall: {results[-1]['jamming_recall']:.4f} | "
            f"F1: {results[-1]['jamming_f1']:.4f} | "
            f"PR-AUC: {results[-1]['pr_auc']:.4f}"
        )

    output = PROJECT / "05_Results"
    output.mkdir(parents=True, exist_ok=True)

    result_df = pd.DataFrame(results)
    result_df.to_csv(
        output / "xgboost_fold_results.csv",
        index=False, encoding="utf-8-sig"
    )

    importance_df = pd.concat(importances, axis=1).mean(axis=1)
    importance_df.sort_values(ascending=False).to_csv(
        output / "xgboost_feature_importance.csv",
        header=["mean_importance"], encoding="utf-8-sig"
    )

    print("\n--- DORT FOLD SONUCLARI ---")
    print(result_df.round(4).to_string(index=False))

    print("\n--- ORTALAMA SONUCLAR ---")
    print(result_df.drop(columns="fold").mean().round(4))

    print("\nSonuclar kaydedildi:", output)


if __name__ == "__main__":
    main()
