
import numpy as np
from pathlib import Path

# Veri dosyasının konumu
DATA_PATH = Path(
    "Processed data/GNSS_Research/05_Hybrid_Models/"
    "TriFuse_CNN_GRU/trifuse_windows_5s_stride2.npz"
)

# Veriyi yükle
data = np.load(DATA_PATH, allow_pickle=True)

X = data["X"]
y = data["y"]
groups = data["groups"]
folds = data["folds"]
feature_names = data["feature_names"]

print("=== TRIFUSE VERİ KONTROLÜ ===")

print("X boyutu:", X.shape)
print("y boyutu:", y.shape)
print("Grup sayısı:", len(np.unique(groups)))
print("Özellik sayısı:", len(feature_names))

print("\n=== SINIF DAĞILIMI ===")
classes, counts = np.unique(y, return_counts=True)

for cls, count in zip(classes, counts):
    name = "SPOOFING" if cls == 0 else "JAMMING"
    print(f"{name}: {count}")

print("\n=== KAT BAZLI KONTROL ===")

for fold in sorted(np.unique(folds)):
    mask = folds == fold

    fold_y = y[mask]
    fold_groups = groups[mask]

    spoofing = np.sum(fold_y == 0)
    jamming = np.sum(fold_y == 1)

    print(f"\nFold {fold}")
    print("Pencere sayısı:", np.sum(mask))
    print("Spoofing:", spoofing)
    print("Jamming:", jamming)
    print("Grup sayısı:", len(np.unique(fold_groups)))

print("\n=== GRUP AYRIMI KONTROLÜ ===")

group_fold_counts = {}

for group in np.unique(groups):
    group_mask = groups == group
    group_fold_counts[group] = len(np.unique(folds[group_mask]))

crossing_groups = [
    group for group, count in group_fold_counts.items()
    if count > 1
]

print("Birden fazla fold'a dağılan grup:", len(crossing_groups))

if len(crossing_groups) == 0:
    print("BAŞARILI: Grup ayrımı korunuyor.")
else:
    print("HATA: Bazı gruplar birden fazla fold'a dağılmış!")
    print(crossing_groups)

print("\nVeri kontrolü tamamlandı.")
