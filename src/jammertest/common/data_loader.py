import pandas as pd
import numpy as np

from .config import (
    GROUP_A_FILE,
    GROUP_B_FILE,
    LOSO_FILE,
    GROUP_A_FEATURES,
    GROUP_B_FEATURES,
    CLASS_TO_ID,
    N_LOSO_FOLDS,
)


def load_loso_membership():
    if not LOSO_FILE.exists():
        raise FileNotFoundError(f"LOSO dosyasi bulunamadi: {LOSO_FILE}")

    membership = pd.read_csv(LOSO_FILE)

    required = {"fold", "scenario", "role"}
    missing = required - set(membership.columns)
    if missing:
        raise ValueError(f"LOSO dosyasinda eksik kolonlar: {sorted(missing)}")

    fold_values = membership["fold"].astype(str).str.strip()
    fold_numbers = fold_values.str.extract(r"(\d+)$", expand=False)

    if fold_numbers.isna().any():
        raise ValueError(
            f"Fold isimleri cozumlenemedi: "
            f"{fold_values[fold_numbers.isna()].unique().tolist()}"
        )

    membership["fold"] = fold_numbers.astype(int)

    membership["scenario"] = membership["scenario"].astype(str).str.strip()
    membership["role"] = membership["role"].astype(str).str.strip().str.upper()

    if set(membership["role"].unique()) != {"TRAIN", "TEST"}:
        raise ValueError("LOSO role degerleri TRAIN ve TEST olmali.")

    fold_ids = sorted(membership["fold"].unique())
    if len(fold_ids) != N_LOSO_FOLDS:
        raise ValueError(
            f"{N_LOSO_FOLDS} fold bekleniyordu, {len(fold_ids)} bulundu."
        )

    for fold_id, part in membership.groupby("fold"):
        train_count = (part["role"] == "TRAIN").sum()
        test_count = (part["role"] == "TEST").sum()

        if train_count != 17 or test_count != 1:
            raise ValueError(
                f"Fold {fold_id}: TRAIN={train_count}, TEST={test_count}"
            )

    test_rows = membership[membership["role"] == "TEST"]
    if test_rows["scenario"].duplicated().any():
        raise ValueError("Bir senaryo birden fazla fold'da TEST olarak atanmis.")

    if test_rows["scenario"].nunique() != N_LOSO_FOLDS:
        raise ValueError("18 farkli test senaryosu bulunamadi.")

    return membership


def load_dataset(feature_group="B"):
    group = str(feature_group).upper()

    if group == "A":
        data_path = GROUP_A_FILE
        features = GROUP_A_FEATURES
    elif group == "B":
        data_path = GROUP_B_FILE
        features = GROUP_B_FEATURES
    else:
        raise ValueError("feature_group yalnizca 'A' veya 'B' olabilir.")

    if not data_path.exists():
        raise FileNotFoundError(f"Veri dosyasi bulunamadi: {data_path}")

    df = pd.read_csv(data_path)

    required = {"scenario", "class", *features}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Veri dosyasinda eksik kolonlar: {sorted(missing)}")

    df["scenario"] = df["scenario"].astype(str).str.strip()
    df["class"] = df["class"].astype(str).str.strip().str.upper()

    unknown_classes = sorted(set(df["class"]) - set(CLASS_TO_ID))
    if unknown_classes:
        raise ValueError(f"Bilinmeyen siniflar: {unknown_classes}")

    scenario_class_counts = df.groupby("scenario")["class"].nunique()
    if (scenario_class_counts != 1).any():
        raise ValueError("Bir senaryoda birden fazla sinif etiketi bulundu.")

    X = df[features].apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)

    y = df["class"].map(CLASS_TO_ID).to_numpy(dtype=np.int64)
    groups = df["scenario"].to_numpy()

    membership = load_loso_membership()
    test_fold_map = (
        membership[membership["role"] == "TEST"]
        .set_index("scenario")["fold"]
        .to_dict()
    )

    dataset_scenarios = set(groups)
    split_scenarios = set(test_fold_map)

    if dataset_scenarios != split_scenarios:
        missing_from_splits = sorted(dataset_scenarios - split_scenarios)
        missing_from_data = sorted(split_scenarios - dataset_scenarios)
        raise ValueError(
            "Veri/LOSO senaryo uyusmazligi. "
            f"Veride olup splitte olmayanlar: {missing_from_splits}; "
            f"Splitte olup veride olmayanlar: {missing_from_data}"
        )

    folds = np.array(
        [test_fold_map[scenario] for scenario in groups],
        dtype=np.int64,
    )

    if X.isna().all(axis=1).any():
        raise ValueError("Butun secili ozellikleri eksik olan satir bulundu.")

    return {
        "X": X.to_numpy(dtype=np.float32),
        "y": y,
        "groups": groups,
        "folds": folds,
        "feature_names": list(features),
        "metadata": df.drop(columns=features).copy(),
        "membership": membership,
        "feature_group": group,
    }


if __name__ == "__main__":
    for group in ("A", "B"):
        data = load_dataset(group)
        print(f"\nGROUP {group}")
        print("X:", data["X"].shape)
        print("Sinif sayilari:", dict(zip(*np.unique(data["y"], return_counts=True))))
        print("Senaryo sayisi:", len(np.unique(data["groups"])))
        print("Fold sayisi:", len(np.unique(data["folds"])))
        print("Eksik deger:", int(np.isnan(data["X"]).sum()))
        print("Ozellik sayisi:", len(data["feature_names"]))

    print("\nORTAK VERI YUKLEYICI KONTROLU BASARILI.")
