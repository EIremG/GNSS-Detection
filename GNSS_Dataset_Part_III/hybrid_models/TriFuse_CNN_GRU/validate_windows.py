from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "trifuse_windows_5s_stride2_v2.npz"

REQUIRED_KEYS = {
    "X", "y", "groups", "folds",
    "timestamps", "feature_names",
    "window_size", "stride"
}

errors = []
warnings = []


def error(message):
    errors.append(message)
    print("[HATA]", message)


def warning(message):
    warnings.append(message)
    print("[UYARI]", message)


print("\n--- TRIFUSE PENCERE VERISI DOGRULAMA ---")
print("Dosya:", DATA_PATH)

if not DATA_PATH.exists():
    raise FileNotFoundError(DATA_PATH)

with np.load(DATA_PATH, allow_pickle=False) as data:

    missing = REQUIRED_KEYS - set(data.files)

    if missing:
        raise ValueError(f"Eksik NPZ alanlari: {sorted(missing)}")

    X = data["X"]
    y = data["y"]
    groups = data["groups"]
    folds = data["folds"]
    timestamps = data["timestamps"]
    feature_names = data["feature_names"]
    window_size = int(data["window_size"])
    stride = int(data["stride"])

    print("\n--- BOYUT KONTROLU ---")
    print("X:", X.shape, X.dtype)
    print("y:", y.shape, y.dtype)
    print("groups:", groups.shape)
    print("folds:", folds.shape)
    print("timestamps:", timestamps.shape)
    print("Ozellik sayisi:", len(feature_names))
    print("Window size:", window_size)
    print("Stride:", stride)

    if X.ndim != 3:
        error("X uc boyutlu olmali.")

    if y.ndim != 1:
        error("y tek boyutlu olmali.")

    if X.ndim == 3:
        if X.shape[0] != len(y):
            error("X ve y pencere sayilari uyusmuyor.")
        if X.shape[1] != window_size:
            error("X zaman boyutu window_size ile uyusmuyor.")
        if X.shape[2] != len(feature_names):
            error("X ozellik sayisi feature_names ile uyusmuyor.")

    for name, arr in [
        ("groups", groups),
        ("folds", folds),
        ("timestamps", timestamps)
    ]:
        if len(arr) != len(y):
            error(f"{name} uzunlugu y ile uyusmuyor.")

    if window_size <= 0 or stride <= 0:
        error("Window size ve stride pozitif olmali.")

    if len(y) == 0:
        error("Veri seti bos.")

    if len(feature_names) != len(set(feature_names.tolist())):
        error("Tekrarlanan feature isimleri bulundu.")

    if errors:
        raise SystemExit("Boyut kontrolleri basarisiz.")

    print("\n--- SAYISAL DEGER KONTROLU ---")
    nan_count = int(np.isnan(X).sum())
    inf_count = int(np.isinf(X).sum())

    print("NaN:", nan_count)
    print("Inf:", inf_count)

    if inf_count:
        error("X icerisinde Inf degerleri var.")

    if nan_count:
        warning(
            "NaN degerleri mevcut. Egitimde imputasyon "
            "yalnizca egitim verisine fit edilmelidir."
        )

    print("\n--- SINIF KONTROLU ---")
    unique_labels, label_counts = np.unique(y, return_counts=True)

    for label, count in zip(unique_labels, label_counts):
        name = {0: "SPOOFING", 1: "JAMMING"}.get(
            int(label), "BILINMEYEN"
        )
        print(f"{name} ({label}): {count}")

    if not np.isin(y, [0, 1]).all():
        error("Beklenmeyen etiket degerleri bulundu.")

    print("\n--- FOLD DAGILIMI ---")
    unique_folds = np.unique(folds)
    print("Fold degerleri:", unique_folds)

    for fold in unique_folds:
        mask = folds == fold
        print(f"\nFold {fold}")
        print("Pencere:", int(mask.sum()))
        print("SPOOFING:", int(np.sum(y[mask] == 0)))
        print("JAMMING:", int(np.sum(y[mask] == 1)))
        print("NaN:", int(np.isnan(X[mask]).sum()))

        if len(np.unique(y[mask])) < 2:
            warning(f"Fold {fold} iki sinifi birden icermiyor.")

    print("\n--- OLAY GRUBU KONTROLU ---")
    unique_groups = np.unique(groups)
    group_fold_violations = []
    group_class_violations = []

    for group in unique_groups:
        mask = groups == group

        if len(np.unique(folds[mask])) != 1:
            group_fold_violations.append(group)

        if len(np.unique(y[mask])) != 1:
            group_class_violations.append(group)

    print("Toplam grup:", len(unique_groups))
    print("Birden fazla fold'a dagilan grup:",
          len(group_fold_violations))
    print("Birden fazla sinif iceren grup:",
          len(group_class_violations))

    if group_fold_violations:
        error(f"Fold ihlali: {group_fold_violations}")

    if group_class_violations:
        error(f"Sinif ihlali: {group_class_violations}")

    print("\n--- TIMESTAMP KONTROLU ---")
    try:
        parsed = timestamps.astype("datetime64[ns]")
        invalid = np.isnat(parsed)
        print("Gecersiz timestamp:", int(invalid.sum()))

        if invalid.any():
            error("Gecersiz timestamp degerleri bulundu.")

    except (ValueError, TypeError) as exc:
        error(f"Timestamp donusumu basarisiz: {exc}")

    print("\n--- SONUC ---")
    print("Uyari:", len(warnings))
    print("Hata:", len(errors))

    if errors:
        print("VERI DOGRULAMASI BASARISIZ.")
        raise SystemExit(1)

    print("VERI DOGRULAMASI BASARILI.")
