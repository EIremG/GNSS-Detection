from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "trifuse_jammertest_group_B_windows_5s_stride2.npz"

data = np.load(DATA_PATH)

X = data["X"]
y = data["y"]
groups = data["groups"].astype(str)
folds = data["folds"]
timestamps = data["timestamps"]
record_times = data["window_record_timestamps"]
source_indices = data["source_record_indices"]
feature_names = data["feature_names"]
class_names = data["class_names"].tolist()
max_gap = float(data["max_gap_seconds"])

print("\n--- JAMMERTEST TRIFUSE VERI DOGRULAMA ---")

assert X.shape == (len(y), 5, 14)
assert len(X) == len(groups) == len(folds) == len(timestamps)
assert record_times.shape == (len(X), 5)
assert source_indices.shape == (len(X), 5)
assert len(feature_names) == 14
assert len(np.unique(groups)) == 18
assert len(np.unique(folds)) == 18
assert set(np.unique(y)) == {0, 1, 2}
assert np.isfinite(X).all()

print("X:", X.shape)
print("Zaman damgalari:", record_times.shape)
print("Siniflar:", class_names)
print("Senaryo:", len(np.unique(groups)))
print("Fold:", len(np.unique(folds)))

print("\n--- ZAMAN SUREKLILIGI ---")

parsed_times = pd.to_datetime(record_times.ravel(), format="ISO8601", errors="coerce")

assert not parsed_times.isna().any(), "Gecersiz zaman damgasi bulundu."

time_matrix = parsed_times.to_numpy().reshape(-1, 5)
time_diffs = np.diff(time_matrix, axis=1) / np.timedelta64(1, "s")

backward_count = int(np.sum(time_diffs < 0))
large_gap_count = int(np.sum(time_diffs > max_gap))
max_observed_gap = float(np.max(time_diffs))

print("Geriye giden zaman araligi:", backward_count)
print("2 saniyeyi asan pencere ici aralik:", large_gap_count)
print("En buyuk pencere ici zaman farki:", max_observed_gap, "saniye")

assert backward_count == 0
assert large_gap_count == 0

print("\n--- SINIF DAGILIMI ---")
for class_id, name in enumerate(class_names):
    print(f"{name}: {np.sum(y == class_id)}")

print("\n--- SENARYO / FOLD KONTROLU ---")

fold_to_group = {}

for scenario in sorted(np.unique(groups)):
    mask = groups == scenario
    scenario_folds = np.unique(folds[mask])
    scenario_classes = np.unique(y[mask])

    assert len(scenario_folds) == 1
    assert len(scenario_classes) == 1

    fold = int(scenario_folds[0])
    fold_to_group[fold] = scenario

    print(
        f"{scenario:20s} "
        f"pencere={mask.sum():5d} "
        f"fold={fold:2d} "
        f"class={int(scenario_classes[0])}"
    )

assert len(fold_to_group) == 18
assert len(set(fold_to_group.values())) == 18

print("\n--- KAYNAK INDEKSI BILGISI ---")
index_violations = int(np.sum(np.diff(source_indices, axis=1) < 0))
print("Artmayan kaynak indeks araligi:", index_violations)
print("Bu kontrol bilgilendirme amaclidir; zaman siralamasi esas alinmistir.")

print("\n--- SONUC ---")
print("Tum temel veri, zaman ve LOSO kontrolleri basarili.")
