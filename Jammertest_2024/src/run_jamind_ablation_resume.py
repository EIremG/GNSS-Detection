import json
import copy
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import confusion_matrix

import run_jamind_ablation as base


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "reports" / "ablation_jamInd"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
CHECKPOINT_MANIFEST = CHECKPOINT_DIR / "checkpoint_manifest.json"


def atomic_csv(df, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(path)


def atomic_json(data, path):
    temp = path.with_suffix(path.suffix + ".tmp")
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)
    temp.replace(path)


def checkpoint_name(group, model, fold):
    safe = lambda x: re.sub(r"[^A-Za-z0-9_-]", "_", str(x))
    return f"{safe(group)}__{safe(model)}__{safe(fold)}.csv"


def main():
    print("=" * 75)
    print("JAMIND ABLATION - RESUMABLE EXPERIMENT")
    print("=" * 75)

    A = pd.read_csv(base.DATA_DIR / "group_A_18_features.csv")
    B = pd.read_csv(base.DATA_DIR / "group_B_14_features.csv")

    X_A = base.check_dataset(A, "Group A", base.FEATURES_A)
    X_B = base.check_dataset(B, "Group B", base.FEATURES_B)

    if not A[base.IDENTITY].equals(B[base.IDENTITY]):
        raise ValueError("Group A ve B kayıt kimlikleri eşleşmiyor.")

    if len(A) != 28613 or len(B) != 28613:
        raise ValueError("Model-ready kayıt sayısı 28613 değil.")

    if A["scenario"].nunique() != 18:
        raise ValueError("18 senaryo bekleniyordu.")

    features_a_ablated = [
        f for f in base.FEATURES_A
        if f not in base.JAMIND_FEATURES
    ]
    features_b_ablated = [
        f for f in base.FEATURES_B
        if f not in base.JAMIND_FEATURES
    ]

    if len(features_a_ablated) != 16:
        raise ValueError("Group A ablasyon özellik sayısı hatalı.")
    if len(features_b_ablated) != 12:
        raise ValueError("Group B ablasyon özellik sayısı hatalı.")

    fold_plan = pd.read_csv(base.FOLD_FILE)

    if len(fold_plan) != 18:
        raise ValueError("18 LOSO fold bekleniyordu.")

    if set(fold_plan["test_scenario"]) != set(A["scenario"].unique()):
        raise ValueError("LOSO senaryoları veriyle eşleşmiyor.")

    if fold_plan["test_scenario"].duplicated().any():
        raise ValueError("Tekrarlanan test senaryosu bulundu.")

    experiments = [
        ("Group_A_with_jamInd", A, X_A, base.FEATURES_A),
        ("Group_A_without_jamInd", A,
         X_A[features_a_ablated], features_a_ablated),
        ("Group_B_with_jamInd", B, X_B, base.FEATURES_B),
        ("Group_B_without_jamInd", B,
         X_B[features_b_ablated], features_b_ablated),
    ]

    models = base.make_models()

    config = {
        "experiment": "Jammertest 2024 jamInd ablation",
        "records": 28613,
        "fold_count": 18,
        "random_state": base.RANDOM_STATE,
        "classes": base.CLASSES,
        "jamInd_features_removed": base.JAMIND_FEATURES,
        "groups": {
            name: features for name, _, _, features in experiments
        },
        "models": list(models.keys()),
        "fold_scenarios": fold_plan["test_scenario"].astype(str).tolist(),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    if CHECKPOINT_MANIFEST.exists():
        with open(CHECKPOINT_MANIFEST, encoding="utf-8") as f:
            old_config = json.load(f)

        if old_config != config:
            raise ValueError(
                "Checkpoint ayarları mevcut deney ayarlarıyla uyuşmuyor. "
                "Dosyalar korunmuştur; otomatik devam durduruldu."
            )
    else:
        existing = list(CHECKPOINT_DIR.glob("*.csv"))
        if existing:
            raise ValueError(
                "Checkpoint dosyaları var ancak manifest yok. "
                "Güvenlik için devam durduruldu."
            )
        atomic_json(config, CHECKPOINT_MANIFEST)

    print("\nVeri kontrolleri başarılı.")
    print("Kayıt:", len(A))
    print("Senaryo:", A["scenario"].nunique())
    print("LOSO fold:", len(fold_plan))
    print("Checkpoint klasörü:", CHECKPOINT_DIR)

    all_overall = []
    all_class_metrics = []
    all_fold_metrics = []
    all_predictions = []
    all_confusions = []

    for group_name, df, X, feature_names in experiments:
        print("\n" + "=" * 75)
        print(group_name, "-", len(feature_names), "özellik")
        print("=" * 75)

        y = df["class"].astype(str).to_numpy()
        scenarios = df["scenario"].astype(str).to_numpy()

        for model_name, model_template in models.items():
            print("\nModel:", model_name)

            oof_predictions = np.empty(len(df), dtype=object)
            oof_predictions[:] = None

            fold_results = []

            for _, row in fold_plan.iterrows():
                fold_id = str(row["fold"])
                test_scenario = str(row["test_scenario"])

                test_positions = np.flatnonzero(
                    scenarios == test_scenario
                )
                train_positions = np.flatnonzero(
                    scenarios != test_scenario
                )

                if len(test_positions) == 0:
                    raise ValueError(
                        f"{fold_id}: test kaydı bulunamadı."
                    )

                y_test = y[test_positions]
                y_train = y[train_positions]

                if len(np.unique(y_test)) != 1:
                    raise ValueError(
                        f"{fold_id}: test senaryosu tek sınıflı değil."
                    )

                if set(np.unique(y_train)) != set(base.CLASSES):
                    raise ValueError(
                        f"{fold_id}: eğitim sınıfları eksik."
                    )

                cp_file = CHECKPOINT_DIR / checkpoint_name(
                    group_name, model_name, fold_id
                )

                if cp_file.exists():
                    saved = pd.read_csv(cp_file)

                    expected_columns = (
                        ["row_position"] + base.IDENTITY
                        + ["group", "model", "fold",
                           "test_scenario", "y_true",
                           "y_pred", "correct"]
                    )

                    if not all(c in saved.columns for c in expected_columns):
                        raise ValueError(
                            f"Checkpoint sütunları hatalı: {cp_file}"
                        )

                    saved_positions = saved["row_position"].to_numpy(dtype=int)

                    if not np.array_equal(
                        np.sort(saved_positions),
                        np.sort(test_positions)
                    ):
                        raise ValueError(
                            f"Checkpoint kayıt konumları uyuşmuyor: {cp_file}"
                        )

                    saved = saved.sort_values("row_position")
                    saved_positions = saved["row_position"].to_numpy(dtype=int)

                    if not np.array_equal(
                        saved["y_true"].astype(str).to_numpy(),
                        y[saved_positions]
                    ):
                        raise ValueError(
                            f"Checkpoint gerçek etiketleri uyuşmuyor: {cp_file}"
                        )

                    if not (
                        (saved["group"].astype(str) == group_name).all()
                        and (saved["model"].astype(str) == model_name).all()
                        and (saved["fold"].astype(str) == fold_id).all()
                    ):
                        raise ValueError(
                            f"Checkpoint deney kimliği uyuşmuyor: {cp_file}"
                        )

                    y_pred = saved["y_pred"].astype(str).to_numpy()
                    oof_predictions[saved_positions] = y_pred

                    print(
                        f"  {fold_id} | {test_scenario} | "
                        f"checkpoint kullanıldı ({len(saved)} kayıt)"
                    )

                else:
                    X_train = X.iloc[train_positions]
                    X_test = X.iloc[test_positions]

                    model = copy.deepcopy(model_template)

                    if model_name == "XGBoost":
                        y_train_encoded = np.array([
                            base.CLASS_TO_ID[v] for v in y_train
                        ])

                        sample_weights = compute_sample_weight(
                            class_weight="balanced",
                            y=y_train_encoded,
                        )

                        model.fit(
                            X_train,
                            y_train_encoded,
                            sample_weight=sample_weights,
                        )

                        pred_encoded = model.predict(X_test)
                        y_pred = np.array([
                            base.ID_TO_CLASS[int(v)]
                            for v in pred_encoded
                        ])
                    else:
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test).astype(str)

                    oof_predictions[test_positions] = y_pred

                    fold_identity = (
                        df.iloc[test_positions][base.IDENTITY]
                        .reset_index(drop=True)
                    )

                    saved = fold_identity.copy()
                    saved.insert(0, "row_position", test_positions)
                    saved["group"] = group_name
                    saved["model"] = model_name
                    saved["fold"] = fold_id
                    saved["test_scenario"] = test_scenario
                    saved["y_true"] = y_test
                    saved["y_pred"] = y_pred
                    saved["correct"] = (y_test == y_pred)

                    atomic_csv(saved, cp_file)

                    print(
                        f"  {fold_id} | {test_scenario} | "
                        f"kayıt={len(y_test)} | "
                        f"checkpoint kaydedildi"
                    )

                fold_metric, _ = base.calculate_metrics(
                    y_test, y_pred
                )

                fold_results.append({
                    "group": group_name,
                    "model": model_name,
                    "fold": fold_id,
                    "test_scenario": test_scenario,
                    "test_class": y_test[0],
                    "test_records": len(y_test),
                    **fold_metric,
                })

            if any(v is None for v in oof_predictions):
                raise ValueError(
                    f"{group_name}/{model_name}: eksik OOF tahmini."
                )

            overall, class_metrics = base.calculate_metrics(
                y, oof_predictions
            )

            all_overall.append({
                "group": group_name,
                "feature_count": len(feature_names),
                "model": model_name,
                "records": len(df),
                **overall,
            })

            for item in class_metrics:
                all_class_metrics.append({
                    "group": group_name,
                    "model": model_name,
                    **item,
                })

            all_fold_metrics.extend(fold_results)

            pred_df = df[base.IDENTITY].copy()
            pred_df["group"] = group_name
            pred_df["model"] = model_name
            pred_df["y_true"] = y
            pred_df["y_pred"] = oof_predictions
            pred_df["correct"] = (y == oof_predictions)
            all_predictions.append(pred_df)

            cm = confusion_matrix(
                y, oof_predictions, labels=base.CLASSES
            )

            for i, actual_class in enumerate(base.CLASSES):
                for j, predicted_class in enumerate(base.CLASSES):
                    all_confusions.append({
                        "group": group_name,
                        "model": model_name,
                        "actual_class": actual_class,
                        "predicted_class": predicted_class,
                        "count": int(cm[i, j]),
                    })

            print("\n  BİRLEŞTİRİLMİŞ OOF SONUCU")
            print("  Accuracy:", round(overall["accuracy"], 4))
            print("  Balanced Accuracy:",
                  round(overall["balanced_accuracy"], 4))
            print("  Macro-F1:", round(overall["macro_f1"], 4))
            print("  Weighted-F1:", round(overall["weighted_f1"], 4))

    overall_df = pd.DataFrame(all_overall)
    class_df = pd.DataFrame(all_class_metrics)
    fold_df = pd.DataFrame(all_fold_metrics)
    prediction_df = pd.concat(all_predictions, ignore_index=True)
    confusion_df = pd.DataFrame(all_confusions)

    overall_df = overall_df.sort_values(
        ["macro_f1", "balanced_accuracy"],
        ascending=False,
    )

    atomic_csv(overall_df, OUTPUT_DIR / "ablation_overall_metrics.csv")
    atomic_csv(class_df, OUTPUT_DIR / "ablation_class_metrics.csv")
    atomic_csv(fold_df, OUTPUT_DIR / "ablation_fold_metrics.csv")
    atomic_csv(prediction_df, OUTPUT_DIR / "ablation_oof_predictions.csv")
    atomic_csv(confusion_df, OUTPUT_DIR / "ablation_confusion_matrices.csv")

    metric_names = [
        "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"
    ]

    comparison_rows = []

    for base_group in ["Group_A", "Group_B"]:
        with_name = base_group + "_with_jamInd"
        without_name = base_group + "_without_jamInd"

        for model_name in models:
            with_rows = overall_df[
                (overall_df["group"] == with_name)
                & (overall_df["model"] == model_name)
            ]
            without_rows = overall_df[
                (overall_df["group"] == without_name)
                & (overall_df["model"] == model_name)
            ]

            if len(with_rows) != 1 or len(without_rows) != 1:
                raise ValueError("Karşılaştırma için deney sonucu eksik.")

            with_row = with_rows.iloc[0]
            without_row = without_rows.iloc[0]

            result = {
                "base_group": base_group,
                "model": model_name,
                "features_with_jamInd": int(with_row["feature_count"]),
                "features_without_jamInd": int(without_row["feature_count"]),
            }

            for metric in metric_names:
                result[f"{metric}_with_jamInd"] = with_row[metric]
                result[f"{metric}_without_jamInd"] = without_row[metric]
                result[f"{metric}_delta_without_minus_with"] = (
                    without_row[metric] - with_row[metric]
                )

            comparison_rows.append(result)

    comparison_df = pd.DataFrame(comparison_rows)
    atomic_csv(comparison_df, OUTPUT_DIR / "ablation_comparison.csv")

    if base.BASELINE_FILE.exists():
        baseline_df = pd.read_csv(base.BASELINE_FILE)
        reproduction_rows = []

        for baseline_group, current_group in [
            ("Group_A", "Group_A_with_jamInd"),
            ("Group_B", "Group_B_with_jamInd"),
        ]:
            for model_name in models:
                old = baseline_df[
                    (baseline_df["group"] == baseline_group)
                    & (baseline_df["model"] == model_name)
                ]
                new = overall_df[
                    (overall_df["group"] == current_group)
                    & (overall_df["model"] == model_name)
                ]

                if len(old) != 1 or len(new) != 1:
                    continue

                old = old.iloc[0]
                new = new.iloc[0]
                result = {
                    "group": baseline_group,
                    "model": model_name,
                }

                for metric in metric_names:
                    result[f"{metric}_original_baseline"] = float(old[metric])
                    result[f"{metric}_control_rerun"] = float(new[metric])
                    result[f"{metric}_difference"] = (
                        float(new[metric]) - float(old[metric])
                    )

                reproduction_rows.append(result)

        atomic_csv(
            pd.DataFrame(reproduction_rows),
            OUTPUT_DIR / "baseline_reproduction_check.csv",
        )

    manifest = {
        **config,
        "validation": "Leave-One-Scenario-Out",
        "raw_data_modified": False,
        "baseline_parameters_reused": True,
        "hyperparameter_tuning": False,
        "xgboost_class_weights": (
            "Balanced sample weights calculated from each training fold"
        ),
        "completed_fold_checkpoints": len(
            list(CHECKPOINT_DIR.glob("*.csv"))
        ),
        "metrics": metric_names,
    }

    atomic_json(manifest, OUTPUT_DIR / "ablation_manifest.json")

    print("\n" + "=" * 75)
    print("ABLASYON DENEYİ TAMAMLANDI")
    print("=" * 75)
    print("Çıktı klasörü:", OUTPUT_DIR)
    print("\nKarşılaştırma tablosu:")
    print(
        comparison_df[
            [
                "base_group",
                "model",
                "macro_f1_with_jamInd",
                "macro_f1_without_jamInd",
                "macro_f1_delta_without_minus_with",
            ]
        ].to_string(index=False)
    )
    print("\nToplam deney:", len(overall_df))
    print("Toplam fold eğitimi:", len(fold_df))
    print("Toplam OOF tahmini:", len(prediction_df))


if __name__ == "__main__":
    main()
