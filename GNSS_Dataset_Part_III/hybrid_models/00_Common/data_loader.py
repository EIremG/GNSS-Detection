
from pathlib import Path
import pandas as pd
import os

# --------------------------------------------------
# DOSYA YOLLARI
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = Path(
    os.environ.get(
        "GNSS_DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "GNSS_ANA_DENEY_4FOLD.csv"
    )
)
# --------------------------------------------------
# MODELDE KULLANILMAYACAK SÜTUNLAR
# --------------------------------------------------

EXCLUDED_COLUMNS = [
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
]


# --------------------------------------------------
# VERİ SETİNİ YÜKLEME
# --------------------------------------------------

def load_dataset():

    # Veriyi metin olarak oku.
    df = pd.read_csv(
        DATA_PATH,
        dtype=str,
        encoding="utf-8-sig"
    )

    print("\nVeri seti yüklendi.")
    print("Satır sayısı:", len(df))
    print("Sütun sayısı:", len(df.columns))

    # --------------------------------------------------
    # ZAMAN DAMGALARI
    # --------------------------------------------------

    df["rawx_timestamp"] = pd.to_datetime(
        df["rawx_timestamp"],
        errors="coerce"
    )

    df["nav_timestamp"] = pd.to_datetime(
        df["nav_timestamp"],
        errors="coerce"
    )

    # RAWX zaman damgası eksik mi?
    print(
        "\nEksik RAWX timestamp:",
        df["rawx_timestamp"].isna().sum()
    )

    # NAV zaman damgası eksik mi?
    print(
        "Eksik NAV timestamp:",
        df["nav_timestamp"].isna().sum()
    )

    # --------------------------------------------------
    # HEDEF DEĞİŞKEN
    # --------------------------------------------------

    y = df["final_class"].map({
        "SPOOFING": 0,
        "JAMMING": 1
    })

    if y.isna().any():
        raise ValueError(
            "Bilinmeyen veya eksik final_class etiketi bulundu."
        )

    y = y.astype(int)

    # --------------------------------------------------
    # GRUP VE FOLD BİLGİLERİ
    # --------------------------------------------------

    groups = df["event_group"].copy()

    folds = pd.to_numeric(
        df["cv_fold"],
        errors="coerce"
    )

    if groups.isna().any():
        raise ValueError("Eksik event_group bulundu.")

    if folds.isna().any():
        raise ValueError("Eksik cv_fold bulundu.")

    folds = folds.astype(int)

    # --------------------------------------------------
    # ZAMAN SIRALAMASI KONTROLÜ
    # --------------------------------------------------

    print("\nEvent group zaman sıralaması:")

    for group, data in df.groupby(
        "event_group",
        sort=False
    ):

        rawx_sorted = (
            data["rawx_timestamp"]
            .is_monotonic_increasing
        )

        # NAV zamanında NaT olabileceği için
        # yalnızca mevcut zamanları kontrol ediyoruz.
        nav_valid = data["nav_timestamp"].dropna()

        nav_sorted = nav_valid.is_monotonic_increasing

        print(
            group,
            "| RAWX:",
            rawx_sorted,
            "| NAV:",
            nav_sorted
        )

    # Eksik NAV zaman damgası bulunan satırları göster.
    nav_missing = df[
        df["nav_timestamp"].isna()
    ]

    if not nav_missing.empty:

        print("\nEksik NAV timestamp bulunan satırlar:")

        print(
            nav_missing[
                [
                    "rawx_timestamp",
                    "nav_timestamp",
                    "event_group"
                ]
            ].to_string(index=False)
        )

    # --------------------------------------------------
    # ÖZELLİK SÜTUNLARINI BELİRLE
    # --------------------------------------------------

    feature_columns = [
        column
        for column in df.columns
        if column not in EXCLUDED_COLUMNS
    ]

    X = df[feature_columns].copy()

    # --------------------------------------------------
    # SAYISAL VERİ DÖNÜŞÜMÜ
    # --------------------------------------------------

    for column in X.columns:

        X[column] = (
            X[column]
            .astype(str)
            .str.strip()
            .str.replace(",", ".", regex=False)
        )

        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    # Tamamen boş özellikleri kaldır.
    empty_columns = X.columns[
        X.isna().all()
    ].tolist()

    if empty_columns:

        print(
            "\nTamamen boş özellikler kaldırıldı:",
            empty_columns
        )

        X = X.drop(
            columns=empty_columns
        )

    # --------------------------------------------------
    # SON KONTROLLER
    # --------------------------------------------------

    print("\nÖzellik sayısı:", X.shape[1])

    print("\nSınıf dağılımı:")
    print(
        y.map({
            0: "SPOOFING",
            1: "JAMMING"
        }).value_counts()
    )

    print(
        "\nEksik sayısal değer:",
        int(X.isna().sum().sum())
    )

    print(
        "Event group sayısı:",
        groups.nunique()
    )

    print(
        "Fold dağılımı:"
    )

    print(
        folds.value_counts().sort_index()
    )

    return (
        X,
        y,
        groups,
        folds
    )


# --------------------------------------------------
# DOSYA DOĞRUDAN ÇALIŞTIRILIRSA
# --------------------------------------------------

if __name__ == "__main__":

    X, y, groups, folds = load_dataset()

    print("\nİlk 5 özellik satırı:")
    print(X.head())

    print("\nVeri yükleme başarıyla tamamlandı.")
