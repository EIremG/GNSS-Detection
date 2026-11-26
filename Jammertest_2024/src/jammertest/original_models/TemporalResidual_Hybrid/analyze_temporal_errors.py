
from pathlib import Path
import sys
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
COMMON_DIR = BASE_DIR.parent / "00_Common"

sys.path.insert(0, str(COMMON_DIR))
from data_loader import load_dataset

X, y, groups, folds = load_dataset()

data = X.copy()
data["event_group"] = groups
data["fold"] = folds
data["target"] = y

selected_features = [
    "nav_toplam_uydu",
    "nav_kullanilan_uydu",
    "nav_gps_used",
    "nav_glonass_used",
    "nav_beidou_used",
    "nav_galileo_used",
    "nav_cno_min",
    "nav_prRes_count",
    "nav_prRes_mean",
    "nav_prRes_std",
    "rawx_glonass_sayisi",
    "rawx_beidou_sayisi",
    "rawx_galileo_sayisi"
]

jamming_train = data[
    (data["target"] == 1) & (data["fold"] != 2)
]

for group in ["SPOOFING_16", "SPOOFING_22"]:
    spoof = data[
        (data["event_group"] == group) & (data["fold"] == 2)
    ]

    print("\n" + "=" * 65)
    print(group, "| Kayıt:", len(spoof))

    for feature in selected_features:
        if feature not in X.columns:
            continue

        s = spoof[feature].dropna()
        j = jamming_train[feature].dropna()

        print(f"\n{feature}")
        print(
            f"Spoofing: medyan={s.median():.3f}, "
            f"%25={s.quantile(.25):.3f}, "
            f"%75={s.quantile(.75):.3f}"
        )
        print(
            f"Jamming:  medyan={j.median():.3f}, "
            f"%25={j.quantile(.25):.3f}, "
            f"%75={j.quantile(.75):.3f}"
        )

print("\nDağılım analizi tamamlandı.")
