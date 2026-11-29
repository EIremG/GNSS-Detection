from pathlib import Path
import os
import numpy as np
import pandas as pd

# --------------------------------------------------
# 1. YOLLAR VE AYARLAR
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = Path(
    os.environ.get(
        "GNSS_DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "GNSS_ANA_DENEY_4FOLD.csv"
    )
)

# Eski dosyanın üzerine yazmamak için yeni çıktı
OUTPUT_PATH = BASE_DIR / "trifuse_windows_5s_stride2_v2.npz"

WINDOW_SIZE = 5
STRIDE = 2
EXPECTED_INTERVAL_SECONDS = 1.0

EXCLUDED_COLUMNS = {
    "rawx_timestamp",
    "nav_timestamp",
    "final_label",
    "final_class",
    "label_source",
    "event_group",
    "cv_fold",
    "rawx_zip_no",
    "nav_zip_no",
    "span1_zip_no",
    "span2_zip_no",
}

CLASS_MAPPING = {
    "SPOOFING": 0,
    "JAMMING": 1,
}


# --------------------------------------------------
# 2. GİRDİ KONTROLLERİ
# --------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Veri dosyasi bulunamadi: {DATA_PATH}\n"
        "GNSS_DATA_PATH ortam degiskenini kontrol edin."
    )

if OUTPUT_PATH.exists():
    raise FileExistsError(
        f"Cikti dosyasi zaten mevcut: {OUTPUT_PATH}\n"
        "Mevcut dosyanin uzerine yazilmadi."
    )

print("Veri okunuyor:", DATA_PATH)

df = pd.read_csv(
    DATA_PATH,
    dtype=str,
    encoding="utf-8-sig"
)

required_columns = {
    "rawx_timestamp",
    "event_group",
    "final_class",
    "cv_fold",
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Eksik zorunlu sutunlar: {sorted(missing_columns)}"
    )

if df.empty:
    raise ValueError("Veri seti bos.")

if df[list(required_columns)].isna().any().any():
    raise ValueError(
        "Zorunlu sutunlarda eksik deger var."
    )

df["rawx_timestamp"] = pd.to_datetime(
    df["rawx_timestamp"],
    errors="coerce"
)

if df["rawx_timestamp"].isna().any():
    raise ValueError("Gecersiz RAWX zaman damgasi bulundu.")

df["event_group"] = df["event_group"].astype(str).str.strip()
df["final_class"] = df["final_class"].astype(str).str.strip().str.upper()

df["cv_fold"] = pd.to_numeric(
    df["cv_fold"],
    errors="raise"
).astype(int)

if (df["event_group"] == "").any():
    raise ValueError("Bos event_group degeri bulundu.")

unknown_classes = set(df["final_class"].unique()) - set(CLASS_MAPPING)

if unknown_classes:
    raise ValueError(
        f"Taninmayan siniflar: {sorted(unknown_classes)}"
    )


# --------------------------------------------------
# 3. ÖZELLİKLERİN SAYISALLAŞTIRILMASI
# --------------------------------------------------

feature_columns = [
    col for col in df.columns
    if col not in EXCLUDED_COLUMNS
]

if not feature_columns:
    raise ValueError("Kullanilabilir ozellik bulunamadi.")

X = pd.DataFrame(index=df.index)

for col in feature_columns:
    X[col] = pd.to_numeric(
        df[col].astype("string").str.replace(
            ",", ".", regex=False
        ),
        errors="coerce"
    )

# Sonsuz değerleri eksik değer olarak ele al.
X = X.replace([np.inf, -np.inf], np.nan)

all_nan_columns = X.columns[X.isna().all()].tolist()

if all_nan_columns:
    print("Tamamen eksik oldugu icin cikarilan sutunlar:")
    print(all_nan_columns)
    X = X.drop(columns=all_nan_columns)

feature_columns = X.columns.tolist()

if X.shape[1] == 0:
    raise ValueError("Sayisallastirma sonrasi ozellik kalmadi.")

df[feature_columns] = X


# --------------------------------------------------
# 4. OLAY GRUBU VE FOLD KONTROLLERİ
# --------------------------------------------------

group_class_counts = df.groupby("event_group")["final_class"].nunique()
group_fold_counts = df.groupby("event_group")["cv_fold"].nunique()

if (group_class_counts != 1).any():
    raise ValueError(
        "Birden fazla sinif iceren olay gruplari bulundu."
    )

if (group_fold_counts != 1).any():
    raise ValueError(
        "Birden fazla fold iceren olay gruplari bulundu."
    )


# --------------------------------------------------
# 5. ZAMAN SIRALI PENCERE OLUŞTURMA
# --------------------------------------------------

windows = []
labels = []
groups = []
folds = []
start_times = []

skipped_short_segments = 0
created_segment_count = 0
time_gap_count = 0

for group_name, group in df.groupby("event_group", sort=False):

    group = group.sort_values(
        "rawx_timestamp",
        kind="mergesort"
    ).reset_index(drop=True)

    label_name = group["final_class"].iloc[0]
    label = CLASS_MAPPING[label_name]

    fold = int(group["cv_fold"].iloc[0])

    timestamps = group["rawx_timestamp"]
    values = group[feature_columns].to_numpy(dtype=np.float32)

    # Aynı zaman damgası veya geriye giden zaman kabul edilmez.
    deltas = timestamps.diff().dt.total_seconds().to_numpy()

    if len(deltas) > 1 and np.any(deltas[1:] <= 0):
        raise ValueError(
            f"{group_name}: Tekrarlanan veya sirasi bozuk zaman damgasi."
        )

    # Zaman boşluklarında pencere sınırını ayır.
    segment_start = 0

    for position in range(1, len(group) + 1):

        segment_ends = position == len(group)

        if not segment_ends:
            interval = deltas[position]

            if interval != EXPECTED_INTERVAL_SECONDS:
                time_gap_count += 1
                segment_ends = True
            else:
                continue

        segment_values = values[segment_start:position]
        segment_times = timestamps.iloc[segment_start:position]

        created_segment_count += 1

        if len(segment_values) < WINDOW_SIZE:
            skipped_short_segments += 1
        else:
            for start in range(
                0,
                len(segment_values) - WINDOW_SIZE + 1,
                STRIDE
            ):
                end = start + WINDOW_SIZE

                windows.append(segment_values[start:end])
                labels.append(label)
                groups.append(group_name)
                folds.append(fold)
                start_times.append(
                    segment_times.iloc[start].isoformat()
                )

        segment_start = position


# --------------------------------------------------
# 6. BOŞ SONUÇ VE BOYUT KONTROLLERİ
# --------------------------------------------------

if not windows:
    raise ValueError(
        "Hic pencere olusturulamadi. "
        "Window size ve veri uzunluklarini kontrol edin."
    )

X_windows = np.stack(windows).astype(np.float32)

y_windows = np.asarray(labels, dtype=np.int64)
group_windows = np.asarray(groups, dtype=str)
fold_windows = np.asarray(folds, dtype=np.int64)
time_windows = np.asarray(start_times, dtype=str)

if not (
    len(X_windows)
    == len(y_windows)
    == len(group_windows)
    == len(fold_windows)
    == len(time_windows)
):
    raise ValueError("Olusturulan dizilerin uzunluklari uyusmuyor.")

if X_windows.ndim != 3:
    raise ValueError("Pencere verisinin boyutu 3 olmali.")

if X_windows.shape[1] != WINDOW_SIZE:
    raise ValueError("Pencere zaman boyutu beklenen degerde degil.")

if not set(np.unique(y_windows)).issubset({0, 1}):
    raise ValueError("Gecersiz etiket bulundu.")

# Her olay grubu tek fold içerisinde kalmalı.
group_fold_check = pd.DataFrame({
    "group": group_windows,
    "fold": fold_windows
}).groupby("group")["fold"].nunique()

if (group_fold_check > 1).any():
    raise ValueError("Pencere verisinde grup-fold sızıntısı bulundu.")


# --------------------------------------------------
# 7. VERİYİ KAYDETME
# --------------------------------------------------

np.savez_compressed(
    OUTPUT_PATH,
    X=X_windows,
    y=y_windows,
    groups=group_windows,
    folds=fold_windows,
    timestamps=time_windows,
    feature_names=np.asarray(feature_columns, dtype=str),
    window_size=np.asarray(WINDOW_SIZE),
    stride=np.asarray(STRIDE),
)


# --------------------------------------------------
# 8. SONUÇ RAPORU
# --------------------------------------------------

print("\n=== PENCERE VERISI OLUSTURULDU ===")
print("X boyutu:", X_windows.shape)
print("y boyutu:", y_windows.shape)
print("Ozellik sayisi:", len(feature_columns))
print("Olay grubu sayisi:", len(np.unique(group_windows)))
print("Fold sayisi:", len(np.unique(fold_windows)))
print("NaN sayisi:", int(np.isnan(X_windows).sum()))
print("Inf sayisi:", int(np.isinf(X_windows).sum()))

print("\nSinif dagilimi:")
print(
    pd.Series(y_windows)
    .value_counts()
    .rename(index={0: "SPOOFING", 1: "JAMMING"})
)

print("\nFold ve sinif dagilimi:")
summary = pd.DataFrame({
    "fold": fold_windows,
    "class": y_windows
})

print(
    summary.groupby(["fold", "class"])
    .size()
    .rename(index={0: "SPOOFING", 1: "JAMMING"})
)

print("\nZaman boslugu sayisi:", time_gap_count)
print("Olusturulan zaman segmenti:", created_segment_count)
print("Kisa oldugu icin atlanan segment:", skipped_short_segments)

print("\nKaydedilen dosya:")
print(OUTPUT_PATH)
