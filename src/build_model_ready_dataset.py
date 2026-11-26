from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "zenodo_v3"
REPORTS = ROOT / "reports"
OUTPUT = ROOT / "data" / "processed" / "model_ready"

OUTPUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "agcCnt_01", "agcCnt_02",
    "antPower_01", "antPower_02",
    "jamInd_01", "jamInd_02",
    "jammingState_01", "jammingState_02",
    "magI_01", "magI_02",
    "magQ_01", "magQ_02",
    "noisePerMS_01", "noisePerMS_02",
    "ofsI_01", "ofsI_02",
    "ofsQ_01", "ofsQ_02"
]

EXPECTED_ATTACK_TOTAL = 28614
EXPECTED_MODEL_TOTAL = 28613

EXPECTED_CLASS_COUNTS = {
    "JAMMING": 10864,
    "JAMMING+SPOOFING": 4894,
    "SPOOFING": 12855
}

EXPECTED_ATTACK_CLASS_COUNTS = {
    "JAMMING": 10864,
    "JAMMING+SPOOFING": 4894,
    "SPOOFING": 12856
}

print("=" * 75)
print("JAMMERTEST MODEL-READY DATASET OLUŞTURMA")
print("=" * 75)

# --------------------------------------------------
# 1. RAPORLARI YÜKLE
# --------------------------------------------------

labels = pd.read_csv(
    REPORTS / "jammertest_final_label_audit.csv"
)

intervals = pd.read_csv(
    REPORTS / "jammertest_final_attack_intervals.csv"
)

scenario_audit = pd.read_csv(
    REPORTS / "attack_scenario_record_audit_v2.csv"
)

intervals["attack_start"] = pd.to_datetime(
    intervals["attack_start"], errors="coerce"
)

intervals["attack_end"] = pd.to_datetime(
    intervals["attack_end"], errors="coerce"
)

required_label_columns = [
    "scenario",
    "category_folder",
    "info_standardized_class",
    "json_class",
    "label_status"
]

for column in required_label_columns:
    if column not in labels.columns:
        raise ValueError(f"Etiket raporunda sütun eksik: {column}")

if not labels["label_status"].astype(str).eq("MATCH").all():
    raise ValueError("Etiket denetiminde MATCH olmayan kayıt var.")

if not labels["info_standardized_class"].astype(str).eq(
    labels["json_class"].astype(str)
).all():
    raise ValueError("JSON ve INFO sınıfları birbiriyle uyuşmuyor.")

if len(labels) != 18:
    raise ValueError(f"18 senaryo bekleniyordu; bulunan: {len(labels)}")

if len(intervals) != 25:
    raise ValueError(f"25 olay bekleniyordu; bulunan: {len(intervals)}")

if not scenario_audit["status"].astype(str).eq("OK").all():
    raise ValueError("Senaryo dosya denetiminde OK olmayan kayıt var.")

print("\nEtiket ve senaryo raporları doğrulandı.")
print("Senaryo sayısı:", len(labels))
print("Saldırı olayı sayısı:", len(intervals))

# --------------------------------------------------
# 2. SENARYO DOSYALARINI BUL VE SALDIRI PENCERELERİNİ SEÇ
# --------------------------------------------------

scenario_rows = []
attack_frames = []

for _, label_row in labels.iterrows():

    scenario = str(label_row["scenario"]).strip()
    category = str(label_row["category_folder"]).strip()
    cls = str(label_row["info_standardized_class"]).strip()

    audit_match = scenario_audit[
        scenario_audit["scenario"].astype(str).str.strip().eq(scenario)
    ]

    if len(audit_match) != 1:
        raise ValueError(
            f"{scenario}: senaryo denetiminde tekil eşleşme yok."
        )

    audit_row = audit_match.iloc[0]

    if str(audit_row["class"]).strip() != cls:
        raise ValueError(f"{scenario}: sınıf bilgileri uyuşmuyor.")

    relative_path = str(audit_row["mon_file"]).replace("\\", "/")
    mon_path = RAW / Path(relative_path)

    if not mon_path.exists():
        raise FileNotFoundError(f"MON dosyası bulunamadı: {mon_path}")

    if mon_path.parent.name.strip() != scenario:
        raise ValueError(f"{scenario}: klasör adı eşleşmiyor.")

    if mon_path.relative_to(RAW).parts[0].strip() != category:
        raise ValueError(f"{scenario}: kategori klasörü eşleşmiyor.")

    event_rows = intervals[
        intervals["scenario"].astype(str).str.strip().eq(scenario)
        & intervals["category"].astype(str).str.strip().eq(category)
    ]

    if event_rows.empty:
        raise ValueError(f"{scenario}: saldırı aralığı bulunamadı.")

    print(f"\nİşleniyor: {scenario} | {cls}")

    df = pd.read_csv(mon_path, low_memory=False)

    required_columns = ["real_time", "length"] + FEATURES
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{scenario}: MON dosyasında sütun eksik: {missing_columns}"
        )

    df["real_time"] = pd.to_datetime(
        df["real_time"], errors="coerce"
    )

    # Her olay için saldırı maskesini oluştur.
    # Birden fazla olay varsa kayıtlar yalnızca bir kez seçilir.
    union_mask = pd.Series(False, index=df.index)

    for _, event in event_rows.iterrows():
        start = event["attack_start"]
        end = event["attack_end"]

        if pd.isna(start) or pd.isna(end):
            raise ValueError(f"{scenario}: geçersiz olay zaman aralığı.")

        if end < start:
            raise ValueError(f"{scenario}: bitiş başlangıçtan önce.")

        event_mask = df["real_time"].between(
            start, end, inclusive="both"
        )

        union_mask |= event_mask

    selected = df.loc[union_mask].copy()

    selected["source_record_index"] = selected.index
    selected["scenario"] = scenario
    selected["category"] = category
    selected["class"] = cls
    selected["source_file"] = relative_path

    scenario_rows.append({
        "scenario": scenario,
        "class": cls,
        "category": category,
        "full_records": len(df),
        "attack_records": len(selected),
        "event_count": len(event_rows),
        "source_file": relative_path
    })

    attack_frames.append(selected)

    print("  Saldırı penceresi kayıtları:", len(selected))

# --------------------------------------------------
# 3. HAM SALDIRI PENCERESİ VERİ SETİNİ BİRLEŞTİR
# --------------------------------------------------

attack_df = pd.concat(
    attack_frames,
    ignore_index=True
)

print("\n" + "=" * 75)
print("SALDIRI PENCERESİ VERİ SETİ")
print("=" * 75)

print("Toplam kayıt:", len(attack_df))

if len(attack_df) != EXPECTED_ATTACK_TOTAL:
    raise ValueError(
        f"Beklenen 28.614 saldırı kaydı yerine {len(attack_df)} bulundu."
    )

attack_counts = attack_df["class"].value_counts().to_dict()

if attack_counts != EXPECTED_ATTACK_CLASS_COUNTS:
    raise ValueError(
        f"Saldırı sınıf sayıları beklenenle uyuşmuyor: {attack_counts}"
    )

print("\nSınıf dağılımı:")
print(attack_df["class"].value_counts().sort_index())

# --------------------------------------------------
# 4. ÖZELLİKLERİ SAYISAL HALE GETİR VE EKSİKLERİ DENETLE
# --------------------------------------------------

for feature in FEATURES:
    attack_df[feature] = pd.to_numeric(
        attack_df[feature], errors="coerce"
    )

attack_df["length"] = pd.to_numeric(
    attack_df["length"], errors="coerce"
)

missing_per_row = attack_df[FEATURES].isna().sum(axis=1)

all_features_missing = missing_per_row.eq(len(FEATURES))

invalid_mask = (
    pd.to_numeric(attack_df["length"], errors="coerce").eq(0)
    & all_features_missing
)

invalid_rows = attack_df.loc[invalid_mask].copy()

print("\n" + "=" * 75)
print("GEÇERSİZ KAYIT DENETİMİ")
print("=" * 75)

print("Tüm özellikleri eksik kayıt:", int(all_features_missing.sum()))
print("length=0 ve tüm özellikleri eksik:", len(invalid_rows))

if len(invalid_rows) != 1:
    raise ValueError(
        "Tam olarak bir geçersiz saldırı kaydı bekleniyordu. "
        "Beklenmeyen durum; veri seti oluşturulmadı."
    )

invalid_row = invalid_rows.iloc[0]

if invalid_row["scenario"] != "2.1.1":
    raise ValueError("Geçersiz kaydın senaryosu 2.1.1 değil.")

if pd.Timestamp(invalid_row["real_time"]) != pd.Timestamp("2024-09-11 07:31:21.600"):
    raise ValueError("Geçersiz kaydın zaman damgası beklenenle uyuşmuyor.")

# Hariç tutulan kaydın denetim raporu
excluded_report = pd.DataFrame([{
    "scenario": invalid_row["scenario"],
    "class": invalid_row["class"],
    "category": invalid_row["category"],
    "source_record_index": invalid_row["source_record_index"],
    "real_time": invalid_row["real_time"],
    "length": invalid_row["length"],
    "missing_feature_count": int(missing_per_row.loc[invalid_rows.index[0]]),
    "decision": "EXCLUDED_FROM_MODEL_INPUT",
    "reason": "length=0; all 18 model features are missing"
}])

excluded_report.to_csv(
    REPORTS / "model_ready_excluded_records.csv",
    index=False,
    encoding="utf-8-sig"
)

# Yalnızca bu tek kayıt model girdisinden çıkarılır.
model_df = attack_df.loc[~invalid_mask].copy()

# Diğer bütün satırlarda eksik değer olmamalı.
remaining_missing = model_df[FEATURES].isna().sum()

if remaining_missing.sum() != 0:
    raise ValueError(
        "Geçersiz kayıt çıkarıldıktan sonra beklenmeyen eksik değer kaldı:\n"
        + remaining_missing[remaining_missing > 0].to_string()
    )

if len(model_df) != EXPECTED_MODEL_TOTAL:
    raise ValueError(
        f"Beklenen 28.613 model kaydı yerine {len(model_df)} bulundu."
    )

# --------------------------------------------------
# 5. GRUP A VE GRUP B ÖZELLİKLERİNİ BELİRLE
# --------------------------------------------------

constant_features = []
variable_features = []

for feature in FEATURES:
    unique_count = model_df[feature].nunique(dropna=True)

    if unique_count <= 1:
        constant_features.append(feature)
    else:
        variable_features.append(feature)

if len(constant_features) != 4:
    raise ValueError(
        f"4 sabit özellik bekleniyordu; bulunan: {len(constant_features)}"
    )

if len(variable_features) != 14:
    raise ValueError(
        f"14 değişken özellik bekleniyordu; bulunan: {len(variable_features)}"
    )

print("\nSabit özellikler:")
for feature in constant_features:
    print(" -", feature)

print("\nDeğişken özellikler:")
for feature in variable_features:
    print(" -", feature)

# --------------------------------------------------
# 6. SINIF SAYILARINI DOĞRULA
# --------------------------------------------------

model_counts = model_df["class"].value_counts().to_dict()

if model_counts != EXPECTED_CLASS_COUNTS:
    raise ValueError(
        f"Model sınıf sayıları beklenenle uyuşmuyor: {model_counts}"
    )

if model_df["scenario"].nunique() != 18:
    raise ValueError("Model veri setinde 18 senaryo bulunamadı.")

# --------------------------------------------------
# 7. GRUP A VE GRUP B DOSYALARINI OLUŞTUR
# --------------------------------------------------

metadata_columns = [
    "scenario",
    "class",
    "category",
    "real_time",
    "source_record_index",
    "source_file",
    "length"
]

group_a_columns = metadata_columns + FEATURES
group_b_columns = metadata_columns + variable_features

group_a = model_df[group_a_columns].copy()
group_b = model_df[group_b_columns].copy()

group_a_path = OUTPUT / "group_A_18_features.csv"
group_b_path = OUTPUT / "group_B_14_features.csv"

group_a.to_csv(
    group_a_path,
    index=False,
    encoding="utf-8-sig"
)

group_b.to_csv(
    group_b_path,
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 8. İKİ VERİ SETİNİN AYNI KAYITLARI İÇERDİĞİNİ DOĞRULA
# --------------------------------------------------

identity_columns = [
    "scenario",
    "class",
    "real_time",
    "source_record_index"
]

if not group_a[identity_columns].equals(
    group_b[identity_columns]
):
    raise ValueError("Grup A ve Grup B kayıt kimlikleri eşleşmiyor.")

if len(group_a) != len(group_b):
    raise ValueError("Grup A ve Grup B kayıt sayıları farklı.")

# --------------------------------------------------
# 9. SENARYO VE SINIF RAPORLARINI OLUŞTUR
# --------------------------------------------------

scenario_report = (
    model_df.groupby(["scenario", "class"], as_index=False)
    .agg(record_count=("real_time", "size"))
    .sort_values(["class", "scenario"])
)

scenario_report.to_csv(
    REPORTS / "model_ready_scenario_counts.csv",
    index=False,
    encoding="utf-8-sig"
)

class_report = (
    model_df.groupby("class")
    .size()
    .rename("record_count")
    .reset_index()
)

class_report.to_csv(
    REPORTS / "model_ready_class_counts.csv",
    index=False,
    encoding="utf-8-sig"
)

scenario_audit_df = pd.DataFrame(scenario_rows)

scenario_audit_df.to_csv(
    REPORTS / "model_ready_source_scenario_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

# --------------------------------------------------
# 10. ÖZELLİK KÜMESİ RAPORU
# --------------------------------------------------

feature_report = pd.DataFrame([
    {
        "feature_set": "Group A",
        "feature_count": len(FEATURES),
        "record_count": len(group_a),
        "features": ", ".join(FEATURES)
    },
    {
        "feature_set": "Group B",
        "feature_count": len(variable_features),
        "record_count": len(group_b),
        "features": ", ".join(variable_features)
    }
])

feature_report.to_csv(
    REPORTS / "model_ready_feature_set_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

manifest = {
    "dataset": "Jammertest 2024 MON-RF attack-window dataset",
    "task": "three-class attack-type classification",
    "attack_window_records": len(attack_df),
    "model_ready_records": len(model_df),
    "excluded_records": len(invalid_rows),
    "scenario_count": int(model_df["scenario"].nunique()),
    "class_counts": {
        str(k): int(v) for k, v in model_counts.items()
    },
    "group_A": {
        "feature_count": len(FEATURES),
        "features": FEATURES,
        "file": str(group_a_path)
    },
    "group_B": {
        "feature_count": len(variable_features),
        "features": variable_features,
        "file": str(group_b_path)
    },
    "constant_features": constant_features,
    "excluded_record_reason": (
        "One length=0 record with all 18 model features missing"
    ),
    "raw_data_modified": False
}

with (OUTPUT / "model_ready_manifest.json").open(
    "w", encoding="utf-8"
) as f:
    json.dump(manifest, f, ensure_ascii=False, indent=4)

# --------------------------------------------------
# 11. SON KONTROL
# --------------------------------------------------

print("\n" + "=" * 75)
print("MODEL VERİ SETİ OLUŞTURMA TAMAMLANDI")
print("=" * 75)

print("\nSaldırı penceresi ham kayıt sayısı:", len(attack_df))
print("Model için geçerli kayıt sayısı:", len(model_df))
print("Hariç tutulan kayıt sayısı:", len(invalid_rows))
print("Senaryo sayısı:", model_df["scenario"].nunique())

print("\nSınıf dağılımı:")
print(class_report.to_string(index=False))

print("\nÖzellik kümeleri:")
print(feature_report[["feature_set", "feature_count", "record_count"]].to_string(index=False))

print("\nGrup A:", group_a_path)
print("Grup B:", group_b_path)

print("\nOluşturulan raporlar:")
for name in [
    "model_ready_excluded_records.csv",
    "model_ready_scenario_counts.csv",
    "model_ready_class_counts.csv",
    "model_ready_source_scenario_audit.csv",
    "model_ready_feature_set_summary.csv"
]:
    print(REPORTS / name)

print("\nManifest:", OUTPUT / "model_ready_manifest.json")

print("\nBÜTÜN KONTROLLER BAŞARILI.")
print("Ham CSV dosyaları değiştirilmedi.")
