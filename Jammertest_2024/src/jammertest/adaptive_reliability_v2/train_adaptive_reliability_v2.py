from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    confusion_matrix, classification_report
)

# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[3]
DATA_FILE = (
    BASE_DIR.parent / "data" / "processed" /
    "model_ready" / "group_B_14_features.csv"
)
LOSO_FILE = BASE_DIR / "reports" / "loso_fold_membership.csv"
OUTPUT_DIR = BASE_DIR / "reports" / "adaptive_reliability_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
INNER_FOLDS = 3
CLASS_IDS = np.array([0, 1, 2])
CLASS_NAMES = ["JAMMING", "SPOOFING", "JAMMING+SPOOFING"]
EPSILON = 1e-6

FEATURES = [
    "agcCnt_01", "agcCnt_02",
    "jamInd_01", "jamInd_02",
    "magI_01", "magI_02",
    "magQ_01", "magQ_02",
    "noisePerMS_01", "noisePerMS_02",
    "ofsI_01", "ofsI_02",
    "ofsQ_01", "ofsQ_02",
]

CLASS_TO_ID = {
    name: index for index, name in enumerate(CLASS_NAMES)
}


# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Veri dosyasi bulunamadi: {DATA_FILE}")

    if not LOSO_FILE.exists():
        raise FileNotFoundError(f"LOSO dosyasi bulunamadi: {LOSO_FILE}")

    df = pd.read_csv(DATA_FILE)

    required = {"scenario", "class", *FEATURES}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Veri dosyasinda eksik kolonlar: {sorted(missing)}")

    df["scenario"] = df["scenario"].astype(str).str.strip()
    df["class"] = df["class"].astype(str).str.strip().str.upper()

    unknown = sorted(set(df["class"]) - set(CLASS_TO_ID))
    if unknown:
        raise ValueError(f"Bilinmeyen siniflar: {unknown}")

    scenario_class_counts = df.groupby("scenario")["class"].nunique()
    if (scenario_class_counts != 1).any():
        raise ValueError("Bir senaryoda birden fazla sinif etiketi var.")

    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    if X.isna().all(axis=1).any():
        raise ValueError("Tum ozellikleri eksik olan satir bulundu.")

    y = df["class"].map(CLASS_TO_ID).to_numpy(dtype=int)
    groups = df["scenario"].to_numpy(dtype=str)

    membership = pd.read_csv(LOSO_FILE)

    required_split_columns = {"fold", "scenario", "role"}
    missing_split = required_split_columns - set(membership.columns)
    if missing_split:
        raise ValueError(
            f"LOSO dosyasinda eksik kolonlar: {sorted(missing_split)}"
        )

    membership["fold"] = (
        membership["fold"].astype(str).str.extract(r"(\d+)$")[0]
    )
    if membership["fold"].isna().any():
        raise ValueError("LOSO fold numaralari cozumlenemedi.")

    membership["fold"] = membership["fold"].astype(int)
    membership["scenario"] = membership["scenario"].astype(str).str.strip()
    membership["role"] = membership["role"].astype(str).str.strip().str.upper()

    if set(membership["role"].unique()) != {"TRAIN", "TEST"}:
        raise ValueError("LOSO role degerleri TRAIN ve TEST olmali.")

    fold_ids = sorted(membership["fold"].unique())
    if len(fold_ids) != 18:
        raise ValueError(f"18 fold bekleniyordu, {len(fold_ids)} bulundu.")

    test_rows = membership[membership["role"] == "TEST"]
    test_map = test_rows.set_index("scenario")["fold"].to_dict()

    if test_rows["scenario"].duplicated().any():
        raise ValueError("Bir senaryo birden fazla kez TEST olarak atanmis.")

    if len(test_map) != 18:
        raise ValueError("18 farkli test senaryosu bulunamadi.")

    if set(groups) != set(test_map):
        raise ValueError(
            "Veri ve LOSO senaryolari uyusmuyor. "
            f"Veride eksik split: {sorted(set(groups)-set(test_map))}; "
            f"Splitte eksik veri: {sorted(set(test_map)-set(groups))}"
        )

    folds = np.array([test_map[g] for g in groups], dtype=int)

    for fold_id, part in membership.groupby("fold"):
        if (part["role"] == "TRAIN").sum() != 17:
            raise ValueError(f"Fold {fold_id}: 17 TRAIN senaryosu yok.")
        if (part["role"] == "TEST").sum() != 1:
            raise ValueError(f"Fold {fold_id}: 1 TEST senaryosu yok.")

    return (
        X.to_numpy(dtype=float),
        y,
        groups,
        folds,
        df.drop(columns=FEATURES).reset_index(drop=True)
    )


# ============================================================
# MODELS AND PREPROCESSING
# ============================================================

def create_rf():
    return RandomForestClassifier(
        n_estimators=500,
        class_weight="balanced",
        random_state=SEED,
        n_jobs=-1
    )


def create_svm():
    return SVC(
        C=1.0,
        kernel="rbf",
        gamma="scale",
        class_weight="balanced",
        probability=True,
        random_state=SEED
    )


def preprocess(X_train, X_test):
    imputer = SimpleImputer(strategy="median")
    train_imp = imputer.fit_transform(X_train)
    test_imp = imputer.transform(X_test)

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_imp)
    test_scaled = scaler.transform(test_imp)

    return train_imp, test_imp, train_scaled, test_scaled


def align_probabilities(model, X):
    raw = model.predict_proba(X)
    aligned = np.zeros((len(X), 3), dtype=float)

    for column, class_id in enumerate(model.classes_):
        aligned[:, int(class_id)] = raw[:, column]

    return aligned


def check_group_separation(train_groups, validation_groups):
    overlap = set(train_groups).intersection(set(validation_groups))
    if overlap:
        raise ValueError(f"Grup sizintisi tespit edildi: {overlap}")


# ============================================================
# CLASS-WISE RELIABILITY FUSION
# ============================================================

def calculate_classwise_weights(y_true, rf_oof, svm_oof):
    rf_pred = np.argmax(rf_oof, axis=1)
    svm_pred = np.argmax(svm_oof, axis=1)

    rf_f1 = f1_score(
        y_true, rf_pred, labels=CLASS_IDS,
        average=None, zero_division=0
    )
    svm_f1 = f1_score(
        y_true, svm_pred, labels=CLASS_IDS,
        average=None, zero_division=0
    )

    denominator = rf_f1 + svm_f1 + 2 * EPSILON

    rf_weights = (rf_f1 + EPSILON) / denominator
    svm_weights = (svm_f1 + EPSILON) / denominator

    return rf_weights, svm_weights, rf_f1, svm_f1


def classwise_fusion(rf_prob, svm_prob, rf_weights, svm_weights):
    fused = (
        rf_prob * rf_weights.reshape(1, -1)
        + svm_prob * svm_weights.reshape(1, -1)
    )

    row_sums = fused.sum(axis=1, keepdims=True)
    fused = fused / np.clip(row_sums, 1e-12, None)

    return fused


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():
    print("=" * 65)
    print("ADAPTIVE RELIABILITY V2 - CLASS-WISE FUSION")
    print("=" * 65)

    X, y, groups, folds, metadata = load_data()

    if X.shape[1] != 14:
        raise ValueError(f"14 ozellik bekleniyordu: {X.shape[1]}")

    if set(np.unique(y)) != set(CLASS_IDS):
        raise ValueError("Uc sinifin tamami veri setinde bulunmuyor.")

    if len(np.unique(groups)) != 18 or len(np.unique(folds)) != 18:
        raise ValueError("18 senaryo ve 18 LOSO fold bekleniyor.")

    print("Veri boyutu:", X.shape)
    print("Senaryo sayisi:", len(np.unique(groups)))
    print("Sinif dagilimi:", dict(zip(*np.unique(y, return_counts=True))))
    print("V2 cikti klasoru:", OUTPUT_DIR)

    all_predictions = []
    fold_results = []
    weight_results = []

    for outer_fold in sorted(np.unique(folds)):
        print("\n" + "=" * 65)
        print(f"V2 | LOSO {outer_fold}/18")
        print("=" * 65)

        train_idx = np.where(folds != outer_fold)[0]
        test_idx = np.where(folds == outer_fold)[0]

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        groups_train, groups_test = groups[train_idx], groups[test_idx]

        check_group_separation(groups_train, groups_test)

        if set(np.unique(y_train)) != set(CLASS_IDS):
            raise ValueError(f"Fold {outer_fold}: egitimde uc sinif yok.")

        inner_cv = StratifiedGroupKFold(
            n_splits=INNER_FOLDS,
            shuffle=True,
            random_state=SEED
        )

        rf_oof = np.full((len(y_train), 3), np.nan)
        svm_oof = np.full((len(y_train), 3), np.nan)
        validation_count = np.zeros(len(y_train), dtype=int)

        for inner_no, (itr, iva) in enumerate(
            inner_cv.split(X_train, y_train, groups_train), start=1
        ):
            check_group_separation(groups_train[itr], groups_train[iva])

            if set(np.unique(y_train[itr])) != set(CLASS_IDS):
                raise ValueError(
                    f"Dis fold {outer_fold}, ic fold {inner_no}: "
                    "egitimde uc sinif bulunmuyor."
                )

            Xtr_tree, Xva_tree, Xtr_scaled, Xva_scaled = preprocess(
                X_train[itr], X_train[iva]
            )

            rf = create_rf()
            svm = create_svm()

            rf.fit(Xtr_tree, y_train[itr])
            svm.fit(Xtr_scaled, y_train[itr])

            rf_oof[iva] = align_probabilities(rf, Xva_tree)
            svm_oof[iva] = align_probabilities(svm, Xva_scaled)
            validation_count[iva] += 1

            print(f"Ic OOF fold {inner_no}/{INNER_FOLDS} tamamlandi.")

        if not np.all(validation_count == 1):
            raise ValueError("Ic OOF tahminlerinde eksik veya tekrarli kayit var.")

        if np.isnan(rf_oof).any() or np.isnan(svm_oof).any():
            raise ValueError("Ic OOF olasiliklarinda NaN bulundu.")

        rf_w, svm_w, rf_f1, svm_f1 = calculate_classwise_weights(
            y_train, rf_oof, svm_oof
        )

        print("\nSinif bazli guvenilirlik agirliklari:")
        for c, name in enumerate(CLASS_NAMES):
            print(
                f"{name}: RF F1={rf_f1[c]:.4f}, "
                f"SVM F1={svm_f1[c]:.4f}, "
                f"RF agirlik={rf_w[c]:.4f}, "
                f"SVM agirlik={svm_w[c]:.4f}"
            )

            weight_results.append({
                "fold": int(outer_fold),
                "class": name,
                "rf_inner_oof_f1": rf_f1[c],
                "svm_inner_oof_f1": svm_f1[c],
                "rf_weight": rf_w[c],
                "svm_weight": svm_w[c]
            })

        Xtr_tree, Xte_tree, Xtr_scaled, Xte_scaled = preprocess(
            X_train, X_test
        )

        rf_final = create_rf()
        svm_final = create_svm()

        rf_final.fit(Xtr_tree, y_train)
        svm_final.fit(Xtr_scaled, y_train)

        rf_prob = align_probabilities(rf_final, Xte_tree)
        svm_prob = align_probabilities(svm_final, Xte_scaled)

        fused_prob = classwise_fusion(
            rf_prob, svm_prob, rf_w, svm_w
        )
        fused_pred = np.argmax(fused_prob, axis=1)

        fold_results.append({
            "fold": int(outer_fold),
            "test_scenarios": ";".join(sorted(np.unique(groups_test))),
            "test_records": len(test_idx),
            **{
                f"rf_weight_{CLASS_NAMES[c]}": rf_w[c]
                for c in range(3)
            },
            **{
                f"svm_weight_{CLASS_NAMES[c]}": svm_w[c]
                for c in range(3)
            }
        })

        output = metadata.iloc[test_idx].copy().reset_index(drop=True)
        output["fold"] = int(outer_fold)
        output["true_label"] = y_test
        output["rf_prediction"] = np.argmax(rf_prob, axis=1)
        output["svm_prediction"] = np.argmax(svm_prob, axis=1)
        output["fused_prediction"] = fused_pred

        for c, name in enumerate(CLASS_NAMES):
            output[f"rf_prob_{name}"] = rf_prob[:, c]
            output[f"svm_prob_{name}"] = svm_prob[:, c]
            output[f"fused_prob_{name}"] = fused_prob[:, c]

        all_predictions.append(output)

        print(
            f"LOSO {outer_fold} tamamlandi. "
            f"Test kaydi: {len(test_idx)}"
        )

    # ========================================================
    # GLOBAL OOF METRICS
    # ========================================================

    predictions = pd.concat(all_predictions, ignore_index=True)

    if len(predictions) != len(y):
        raise ValueError("OOF tahmin sayisi veri setiyle ayni degil.")

    if "source_record_index" in predictions.columns:
        duplicate_cols = [
            c for c in ["scenario", "source_file", "source_record_index"]
            if c in predictions.columns
        ]
        if predictions.duplicated(subset=duplicate_cols).any():
            raise ValueError("Bir kayit birden fazla kez test edilmis.")

    yt = predictions["true_label"].to_numpy(dtype=int)
    yp = predictions["fused_prediction"].to_numpy(dtype=int)
    prob = predictions[
        [f"fused_prob_{name}" for name in CLASS_NAMES]
    ].to_numpy(dtype=float)

    overall = {
        "model": "AdaptiveReliability-V2-ClassWise",
        "dataset": "Jammertest_Group_B",
        "records": len(yt),
        "scenarios": len(np.unique(groups)),
        "accuracy": accuracy_score(yt, yp),
        "balanced_accuracy": balanced_accuracy_score(yt, yp),
        "macro_precision": precision_score(
            yt, yp, labels=CLASS_IDS, average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            yt, yp, labels=CLASS_IDS, average="macro", zero_division=0
        ),
        "macro_f1": f1_score(
            yt, yp, labels=CLASS_IDS, average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            yt, yp, labels=CLASS_IDS, average="weighted", zero_division=0
        ),
        "macro_roc_auc_ovr": roc_auc_score(
            yt, prob, labels=CLASS_IDS,
            multi_class="ovr", average="macro"
        ),
        "macro_average_precision": average_precision_score(
            np.eye(3)[yt], prob, average="macro"
        )
    }

    class_report = classification_report(
        yt, yp, labels=CLASS_IDS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    # ========================================================
    # SAVE RESULTS
    # ========================================================

    pd.DataFrame([overall]).to_csv(
        OUTPUT_DIR / "adaptive_reliability_v2_overall_metrics.csv",
        index=False, encoding="utf-8-sig"
    )

    predictions.to_csv(
        OUTPUT_DIR / "adaptive_reliability_v2_oof_predictions.csv",
        index=False, encoding="utf-8-sig"
    )

    pd.DataFrame(fold_results).to_csv(
        OUTPUT_DIR / "adaptive_reliability_v2_fold_results.csv",
        index=False, encoding="utf-8-sig"
    )

    pd.DataFrame(weight_results).to_csv(
        OUTPUT_DIR / "adaptive_reliability_v2_classwise_weights.csv",
        index=False, encoding="utf-8-sig"
    )

    pd.DataFrame(
        confusion_matrix(yt, yp, labels=CLASS_IDS),
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(
        OUTPUT_DIR / "adaptive_reliability_v2_confusion_matrix.csv",
        encoding="utf-8-sig"
    )

    pd.DataFrame(class_report).transpose().to_csv(
        OUTPUT_DIR / "adaptive_reliability_v2_classification_report.csv",
        encoding="utf-8-sig"
    )

    with open(
        OUTPUT_DIR / "adaptive_reliability_v2_summary.txt",
        "w", encoding="utf-8"
    ) as f:
        f.write("ADAPTIVE RELIABILITY V2 - CLASS-WISE FUSION\n\n")
        for key, value in overall.items():
            f.write(f"{key}: {value}\n")

        f.write("\nCLASSIFICATION REPORT\n")
        f.write(classification_report(
            yt, yp, labels=CLASS_IDS,
            target_names=CLASS_NAMES, zero_division=0
        ))

        f.write("\nCONFUSION MATRIX\n")
        f.write(str(confusion_matrix(yt, yp, labels=CLASS_IDS)))

    print("\n" + "=" * 65)
    print("V2 - BIRLESIK 18-LOSO OOF SONUCLARI")
    print("=" * 65)

    for key, value in overall.items():
        print(f"{key}: {value}")

    print("\nSinif raporu:")
    print(classification_report(
        yt, yp, labels=CLASS_IDS,
        target_names=CLASS_NAMES, zero_division=0
    ))

    print("Confusion matrix:")
    print(confusion_matrix(yt, yp, labels=CLASS_IDS))

    print("\nTum V2 sonuclari kaydedildi:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
