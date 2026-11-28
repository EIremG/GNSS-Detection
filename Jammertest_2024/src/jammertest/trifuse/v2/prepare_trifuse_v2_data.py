
from pathlib import Path
import numpy as np
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[4]
RAW_ROOT = ROOT / "data" / "raw" / "zenodo_v3"
INPUT_PATH = ROOT / "data" / "processed" / "model_ready" / "group_B_14_features.csv"

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "trifuse_v2_aligned_records.npz"
REPORT_PATH = BASE_DIR / "results" / "trifuse_v2_alignment_report.json"

CLASS_NAMES = ["JAMMING", "SPOOFING", "JAMMING+SPOOFING"]

RF_FEATURES = [
    "agcCnt_01", "agcCnt_02",
    "jamInd_01", "jamInd_02",
    "magI_01", "magI_02",
    "magQ_01", "magQ_02",
    "noisePerMS_01", "noisePerMS_02",
    "ofsI_01", "ofsI_02",
    "ofsQ_01", "ofsQ_02"
]

NAV_FEATURES = [
    "fixType", "flags", "gSpeed", "hAcc",
    "headAcc", "headMot", "numSV", "pDOP",
    "sAcc", "tAcc", "vAcc", "velD", "velE", "velN"
]


def align_nav_records(group, nav, nav_features):
    aligned = group.copy()

    for feature in nav_features:
        aligned[feature] = np.nan

    reused_records = 0
    unmatched_records = 0

    nav_groups = {
        timestamp: nav_group
        for timestamp, nav_group in nav.groupby("_time", sort=False)
    }

    for timestamp, mon_group in group.groupby("_time", sort=False):
        nav_group = nav_groups.get(timestamp)

        if nav_group is None or len(nav_group) == 0:
            unmatched_records += len(mon_group)
            continue

        mon_indices = mon_group.index.tolist()
        nav_values = nav_group[nav_features].reset_index(drop=True)

        # Tek NAV kaydı varsa aynı zaman damgasındaki MON
        # kayıtlarına bu NAV durumu atanır.
        if len(nav_group) == 1:
            selected = pd.concat(
                [nav_values] * len(mon_group),
                ignore_index=True
            )

            reused_records += max(0, len(mon_group) - 1)

        # MON ve NAV kayıt sayıları eşitse sıralı eşleştirme.
        elif len(nav_group) == len(mon_group):
            selected = nav_values

        # Belirsiz çoklu eşleşmelerde tahmin yapılmaz.
        else:
            raise ValueError(
                f"Belirsiz MON-NAV eşleşmesi: {timestamp}, "
                f"MON={len(mon_group)}, NAV={len(nav_group)}"
            )

        for feature in nav_features:
            aligned.loc[mon_indices, feature] = (
                selected[feature].to_numpy()
            )

    return aligned, reused_records, unmatched_records


def main():
    data = pd.read_csv(INPUT_PATH)

    required = [
        "scenario", "class", "real_time",
        "source_record_index", "source_file"
    ] + RF_FEATURES

    missing = [c for c in required if c not in data.columns]

    if missing:
        raise ValueError(
            f"Model-ready sütunları eksik: {missing}"
        )

    data["real_time"] = pd.to_datetime(
        data["real_time"], errors="coerce"
    )

    if data["real_time"].isna().any():
        raise ValueError("Geçersiz MON zaman damgası bulundu.")

    if not set(data["class"].unique()).issubset(set(CLASS_NAMES)):
        raise ValueError("Beklenmeyen sınıf etiketi bulundu.")

    rf_parts = []
    nav_parts = []
    mask_parts = []

    labels = []
    groups = []
    timestamps = []
    source_indices = []

    missing_nav_files = []
    unmatched_records = 0
    reused_nav_records = 0

    for source_file, group in data.groupby(
        "source_file", sort=True
    ):
        relative_path = Path(str(source_file))
        nav_path = RAW_ROOT / relative_path.parent / "nav_pvt.csv"

        if not nav_path.exists():
            missing_nav_files.append(str(nav_path))
            continue

        group = group.sort_values(
            "source_record_index", kind="stable"
        ).copy()

        nav = pd.read_csv(nav_path)

        required_nav = ["real_time"] + NAV_FEATURES + ["iTOW"]
        absent = [
            c for c in required_nav
            if c not in nav.columns
        ]

        if absent:
            raise ValueError(
                f"NAV sütunları eksik: {nav_path} -> {absent}"
            )

        group["_time"] = pd.to_datetime(
            group["real_time"], errors="coerce"
        )

        nav["_time"] = pd.to_datetime(
            nav["real_time"], errors="coerce"
        )

        if group["_time"].isna().any():
            raise ValueError(
                f"MON zaman damgası hatalı: {source_file}"
            )

        if nav["_time"].isna().any():
            raise ValueError(
                f"NAV zaman damgası hatalı: {nav_path}"
            )

        nav = nav.reset_index(drop=True)

        # MON-NAV zaman damgası eşleştirmesi.
        merged, reused, unmatched = align_nav_records(
            group, nav, NAV_FEATURES
        )

        reused_nav_records += reused
        unmatched_records += unmatched

        # Zaman damgası NAV dosyasında bulunuyorsa maske 1.
        nav_times = set(nav["_time"].tolist())

        present = np.asarray(
            [
                1.0 if timestamp in nav_times else 0.0
                for timestamp in merged["_time"]
            ],
            dtype=np.float32
        )

        rf = merged[RF_FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )

        nav_values = merged[NAV_FEATURES].apply(
            pd.to_numeric, errors="coerce"
        )

        # UBX NAV-PVT doğruluk alanlarındaki sentinel değerler.
        for col in ["hAcc", "tAcc", "vAcc"]:
            nav_values.loc[
                nav_values[col] > 1_000_000, col
            ] = np.nan

        rf_parts.append(
            rf.to_numpy(dtype=np.float32)
        )

        nav_parts.append(
            nav_values.to_numpy(dtype=np.float32)
        )

        mask_parts.append(present)

        labels.extend(merged["class"].tolist())
        groups.extend(merged["scenario"].astype(str).tolist())

        timestamps.extend(
            merged["_time"].dt.strftime(
                "%Y-%m-%dT%H:%M:%S.%f"
            ).tolist()
        )

        source_indices.extend(
            merged["source_record_index"].astype(np.int64).tolist()
        )

    if missing_nav_files:
        raise FileNotFoundError(
            "NAV dosyaları bulunamadı:\n" +
            "\n".join(missing_nav_files)
        )

    if not rf_parts:
        raise ValueError("Hiçbir veri grubu işlenemedi.")

    X_rf = np.concatenate(rf_parts).astype(np.float32)
    X_nav = np.concatenate(nav_parts).astype(np.float32)
    nav_mask = np.concatenate(mask_parts).astype(np.float32)

    y = np.asarray(
        [CLASS_NAMES.index(label) for label in labels],
        dtype=np.int64
    )

    groups = np.asarray(groups, dtype=str)
    timestamps = np.asarray(timestamps, dtype=str)
    source_indices = np.asarray(source_indices, dtype=np.int64)

    unique_groups = sorted(np.unique(groups).tolist())

    fold_map = {
        name: i for i, name in enumerate(unique_groups)
    }

    folds = np.asarray(
        [fold_map[name] for name in groups],
        dtype=np.int64
    )

    if len(y) != len(data):
        raise ValueError(
            f"Kayıt sayısı değişti! "
            f"Beklenen: {len(data)}, bulunan: {len(y)}"
        )

    if X_rf.shape != (len(y), len(RF_FEATURES)):
        raise ValueError(f"RF boyutu hatalı: {X_rf.shape}")

    if X_nav.shape != (len(y), len(NAV_FEATURES)):
        raise ValueError(f"NAV boyutu hatalı: {X_nav.shape}")

    if len(unique_groups) != 18:
        raise ValueError(
            f"18 senaryo bekleniyordu, bulunan: {len(unique_groups)}"
        )

    if not np.isfinite(X_rf).all():
        raise ValueError("RF verisinde NaN/Inf var.")

    if int(nav_mask.sum()) + unmatched_records != len(y):
        raise ValueError("NAV eşleşme maskesi tutarsız.")

    np.savez_compressed(
        OUTPUT_PATH,
        X_rf=X_rf,
        X_nav=X_nav,
        nav_mask=nav_mask,
        y=y,
        groups=groups,
        folds=folds,
        timestamps=timestamps,
        source_indices=source_indices,
        rf_feature_names=np.asarray(RF_FEATURES),
        nav_feature_names=np.asarray(NAV_FEATURES),
        class_names=np.asarray(CLASS_NAMES)
    )

    report = {
        "records": int(len(y)),
        "scenario_count": int(len(unique_groups)),
        "rf_feature_count": len(RF_FEATURES),
        "nav_feature_count": len(NAV_FEATURES),
        "nav_unmatched_records": int(unmatched_records),
        "nav_matched_records": int(nav_mask.sum()),
        "nav_match_percentage": round(
            100 * float(nav_mask.mean()), 4
        ),
        "nav_reused_records": int(reused_nav_records),
        "nav_missing_mask_count": int(
            (nav_mask == 0).sum()
        ),
        "rf_nan_count": int(np.isnan(X_rf).sum()),
        "nav_nan_count": int(np.isnan(X_nav).sum()),
        "class_distribution": {
            name: int((y == i).sum())
            for i, name in enumerate(CLASS_NAMES)
        },
        "scenario_folds": fold_map,
        "rf_features": RF_FEATURES,
        "nav_features": NAV_FEATURES
    }

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n--- TRIFUSE V2 VERİ HAZIRLAMA ---")
    print("RF shape:", X_rf.shape)
    print("NAV shape:", X_nav.shape)
    print("NAV mask shape:", nav_mask.shape)
    print("Kayıt sayısı:", len(y))
    print("Senaryo sayısı:", len(unique_groups))
    print("NAV eşleşmeyen:", unmatched_records)
    print("NAV yeniden kullanılan:", reused_nav_records)
    print(
        "NAV eşleşme oranı:",
        report["nav_match_percentage"], "%"
    )
    print("RF NaN:", np.isnan(X_rf).sum())
    print("NAV NaN:", np.isnan(X_nav).sum())
    print("Sınıf dağılımı:", report["class_distribution"])
    print("Kaydedildi:", OUTPUT_PATH)
    print("Rapor:", REPORT_PATH)


if __name__ == "__main__":
    main()

