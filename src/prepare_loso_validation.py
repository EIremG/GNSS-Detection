from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "model_ready"
REPORTS = ROOT / "reports"

A = pd.read_csv(DATA / "group_A_18_features.csv")
B = pd.read_csv(DATA / "group_B_14_features.csv")

EXPECTED_CLASSES = [
    "JAMMING",
    "JAMMING+SPOOFING",
    "SPOOFING"
]

IDENTITY = [
    "scenario",
    "class",
    "real_time",
    "source_record_index"
]

print("=" * 70)
print("LEAVE-ONE-SCENARIO-OUT DOĞRULAMA PLANI")
print("=" * 70)

# --------------------------------------------------
# 1. VERİ SETİ EŞLEŞMESİ
# --------------------------------------------------

if len(A) != 28613 or len(B) != 28613:
    raise ValueError("Veri seti kayıt sayıları beklenenle uyuşmuyor.")

if not A[IDENTITY].equals(B[IDENTITY]):
    raise ValueError("Grup A ve Grup B kayıt kimlikleri eşleşmiyor.")

if A[IDENTITY].isna().any().any():
    raise ValueError("Kayıt kimliği alanlarında eksik değer var.")

if A.duplicated(IDENTITY).any():
    raise ValueError("Kayıt kimliklerinde beklenmeyen tekrar var.")

# --------------------------------------------------
# 2. SENARYO VE SINIF YAPISI
# --------------------------------------------------

scenario_info = (
    A.groupby("scenario")
    .agg(
        class_count=("class", "nunique"),
        class_name=("class", "first"),
        record_count=("class", "size")
    )
    .reset_index()
)

if len(scenario_info) != 18:
    raise ValueError("Tam olarak 18 senaryo bekleniyordu.")

if not scenario_info["class_count"].eq(1).all():
    raise ValueError("Bir senaryoda birden fazla sınıf etiketi var.")

class_scenario_counts = (
    scenario_info.groupby("class_name")["scenario"]
    .count()
    .to_dict()
)

expected_scenario_counts = {
    "JAMMING": 6,
    "JAMMING+SPOOFING": 4,
    "SPOOFING": 8
}

if class_scenario_counts != expected_scenario_counts:
    raise ValueError(
        f"Senaryo sınıf dağılımı beklenenden farklı: "
        f"{class_scenario_counts}"
    )

# --------------------------------------------------
# 3. LOSO FOLD'LARINI OLUŞTUR
# --------------------------------------------------

fold_summary = []
fold_membership = []

scenarios = sorted(A["scenario"].unique())

for fold_number, test_scenario in enumerate(scenarios, start=1):

    fold_id = f"LOSO_{fold_number:02d}"

    test_mask = A["scenario"].eq(test_scenario)

    train_df = A.loc[~test_mask]
    test_df = A.loc[test_mask]

    train_scenarios = sorted(train_df["scenario"].unique())

    test_class = test_df["class"].iloc[0]

    # Test senaryosu eğitimde bulunmamalı.
    if test_scenario in train_scenarios:
        raise ValueError(f"{fold_id}: test senaryosu eğitimde bulundu.")

    # Eğitimde üç sınıf da bulunmalı.
    train_classes = set(train_df["class"].unique())

    if train_classes != set(EXPECTED_CLASSES):
        raise ValueError(
            f"{fold_id}: eğitim kümesinde bir veya daha fazla sınıf eksik."
        )

    if test_df["scenario"].nunique() != 1:
        raise ValueError(f"{fold_id}: test kümesinde birden fazla senaryo var.")

    train_counts = train_df["class"].value_counts().to_dict()

    test_counts = test_df["class"].value_counts().to_dict()

    fold_summary.append({
        "fold": fold_id,
        "test_scenario": test_scenario,
        "test_class": test_class,
        "test_records": len(test_df),
        "train_records": len(train_df),
        "train_scenario_count": len(train_scenarios),
        "train_jamming": train_counts.get("JAMMING", 0),
        "train_combined": train_counts.get("JAMMING+SPOOFING", 0),
        "train_spoofing": train_counts.get("SPOOFING", 0),
        "test_jamming": test_counts.get("JAMMING", 0),
        "test_combined": test_counts.get("JAMMING+SPOOFING", 0),
        "test_spoofing": test_counts.get("SPOOFING", 0)
    })

    # Her fold için senaryo üyelik tablosu
    for scenario in train_scenarios:
        fold_membership.append({
            "fold": fold_id,
            "scenario": scenario,
            "role": "TRAIN"
        })

    fold_membership.append({
        "fold": fold_id,
        "scenario": test_scenario,
        "role": "TEST"
    })

summary = pd.DataFrame(fold_summary)
membership = pd.DataFrame(fold_membership)

# --------------------------------------------------
# 4. OTOMATİK SIZINTI KONTROLLERİ
# --------------------------------------------------

for fold_id, group in membership.groupby("fold"):

    train_set = set(
        group.loc[group["role"] == "TRAIN", "scenario"]
    )

    test_set = set(
        group.loc[group["role"] == "TEST", "scenario"]
    )

    if train_set.intersection(test_set):
        raise ValueError(f"{fold_id}: senaryo sızıntısı bulundu.")

    if len(test_set) != 1 or len(train_set) != 17:
        raise ValueError(f"{fold_id}: senaryo sayıları hatalı.")

# Her senaryo tam olarak bir kez test olmalı.
test_occurrences = (
    membership[membership["role"] == "TEST"]["scenario"]
    .value_counts()
)

if len(test_occurrences) != 18 or not test_occurrences.eq(1).all():
    raise ValueError("Her senaryonun tam bir kez test edilmesi doğrulanamadı.")

# --------------------------------------------------
# 5. RAPORLARI KAYDET
# --------------------------------------------------

summary_path = REPORTS / "loso_fold_summary.csv"
membership_path = REPORTS / "loso_fold_membership.csv"

summary.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)

membership.to_csv(
    membership_path,
    index=False,
    encoding="utf-8-sig"
)

scenario_info.to_csv(
    REPORTS / "loso_scenario_distribution.csv",
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 6. SONUÇ
# --------------------------------------------------

print("\nSenaryo sınıf dağılımı:")
print(
    scenario_info.groupby("class_name")
    .agg(
        scenario_count=("scenario", "count"),
        record_count=("record_count", "sum")
    )
    .to_string()
)

print("\nLOSO fold özeti:")
print(
    summary[
        ["fold", "test_scenario", "test_class",
         "train_records", "test_records"]
    ].to_string(index=False)
)

print("\nToplam fold:", len(summary))
print("Her senaryo tam bir kez test edildi: EVET")
print("Her eğitim kümesinde üç sınıf mevcut: EVET")
print("Eğitim-test senaryo sızıntısı: YOK")

print("\nRaporlar:")
print(summary_path)
print(membership_path)

print("\nBÜTÜN LOSO KONTROLLERİ BAŞARILI.")
