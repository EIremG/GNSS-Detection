from pathlib import Path
import json
import re
import pandas as pd

# ---------------------------------------------------------
# AYARLAR
# ---------------------------------------------------------

ROOT = Path("data/raw/zenodo_v3")
COMMON_FILE = Path("reports/jammertest_common_time.csv")
REPORT_DIR = Path("reports")

# Senaryo UTC saatleri ile CSV saatleri arasındaki gözlenen fark.
# Önceki denetimlerde CSV saatleri UTC'den 2 saat gerideydi.
UTC_OFFSET_HOURS = 2

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# YARDIMCI FONKSİYONLAR
# ---------------------------------------------------------

def read_text(path):
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8-sig", errors="replace")


def read_json(path):
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        print(f"JSON okunamadı: {path} -> {exc}")
        return {}


def extract_info_value(text, field):
    """
    info.txt içinden örneğin:
    Standardized Attack Jamming
    Attack Type Jamming
    gibi satırları okur.
    """
    pattern = rf"^\s*{re.escape(field)}\s*:?\s*(.*?)\s*$"

    for line in text.splitlines():
        match = re.match(pattern, line, flags=re.IGNORECASE)
        if match:
            return match.group(1).strip()

    return ""


def normalize_class(value):
    """
    Saldırı sınıflarını karşılaştırılabilir hale getirir.
    """
    if not value:
        return "UNKNOWN"

    value = str(value).lower()
    value = value.replace("+", " ")
    value = value.replace("&", " ")
    value = re.sub(r"[^a-z ]", " ", value)
    tokens = set(value.split())

    has_jamming = "jamming" in tokens or "jam" in tokens
    has_spoofing = "spoofing" in tokens or "spoof" in tokens
    has_meaconing = "meaconing" in tokens

    if has_meaconing:
        return "MEACONING"

    if has_jamming and has_spoofing:
        return "JAMMING+SPOOFING"

    if has_jamming:
        return "JAMMING"

    if has_spoofing:
        return "SPOOFING"

    return "UNKNOWN"


def parse_csv_time(value):
    return pd.to_datetime(value, errors="coerce")


def parse_utc_to_csv_time(value):
    """
    UTC zamanını, önceki denetimde gözlenen 2 saatlik farkı
    uygulayarak CSV zamanına dönüştürür.
    """
    timestamp = pd.to_datetime(value, utc=True, errors="coerce")

    if pd.isna(timestamp):
        return pd.NaT

    return (
        timestamp.tz_convert(None)
        - pd.Timedelta(hours=UTC_OFFSET_HOURS)
    )


def normalize_event_key(event):
    """
    Başlangıç ve bitiş ifadelerini kaldırır.
    Initial / Continuous ayrımını ve alt senaryo numarasını korur.

    Örnek:
    'Continuous jamming started on other bands (sub-scenario 2.3.3)'
    'Continuous jamming ended (sub-scenario 2.3.3)'

    İki kayıt da aynı anahtara dönüşür.
    """
    value = str(event).lower()

    value = re.sub(
        r"\b(started|ended|start|end)\b",
        " ",
        value
    )

    # Başlangıç açıklamasında bulunan bu ek ifade eşleşmeyi bozmasın.
    value = re.sub(r"\bon other bands\b", " ", value)

    value = re.sub(r"\s+", " ", value)
    return value.strip()


def get_attack_log(data):
    """
    scenario.json içindeki attack_log listesini alır.
    """
    log = data.get("attack_log", [])

    if isinstance(log, list):
        return log

    return []


def get_event_timestamp(event):
    return parse_utc_to_csv_time(event.get("timestamp_utc"))


# ---------------------------------------------------------
# 1. ORTAK ZAMAN RAPORUNU OKU
# ---------------------------------------------------------

if not COMMON_FILE.exists():
    raise FileNotFoundError(
        f"Ortak zaman raporu bulunamadı: {COMMON_FILE}"
    )

common_df = pd.read_csv(COMMON_FILE)

required_columns = {
    "category",
    "folder",
    "common_start",
    "common_end"
}

missing_columns = required_columns - set(common_df.columns)

if missing_columns:
    raise ValueError(
        f"Ortak zaman raporunda eksik sütunlar var: {missing_columns}"
    )


# ---------------------------------------------------------
# 2. SENARYO ETİKET DENETİMİ
# ---------------------------------------------------------

label_rows = []
interval_rows = []

for _, row in common_df.iterrows():

    category = str(row["category"])
    folder = str(row["folder"])

    scenario_dir = ROOT / category / folder

    # Bazı veri yapılarında klasörler doğrudan ROOT altında olabilir.
    if not scenario_dir.exists():
        alternatives = list(ROOT.rglob(folder))
        alternatives = [p for p in alternatives if p.is_dir()]

        if alternatives:
            scenario_dir = alternatives[0]

    info_path = scenario_dir / "info.txt"
    json_path = scenario_dir / "scenario.json"

    info_text = read_text(info_path)
    scenario_data = read_json(json_path)

    # info.txt alanları
    info_attack_type = extract_info_value(
        info_text, "Attack Type"
    )

    info_standardized = extract_info_value(
        info_text, "Standardized Attack"
    )

    # scenario.json alanları
    json_attack_type = scenario_data.get("attack_type", "")
    description = scenario_data.get("description", "")
    scenario_description = scenario_data.get("scenario_description", "")

    # Sınıfları normalize et
    info_class = normalize_class(info_standardized)
    json_class = normalize_class(json_attack_type)

    if info_class == "UNKNOWN":
        label_status = "INFO_STANDARDIZED_MISSING"
    elif json_class == "UNKNOWN":
        label_status = "JSON_ATTACK_TYPE_MISSING"
    elif info_class == json_class:
        label_status = "MATCH"
    else:
        label_status = "CONFLICT"

    # Açıklama alanlarını birleştir.
    full_description = " ".join(
        str(x) for x in [
            description,
            scenario_description
        ] if x
    )

    # Sadece açıklamada geçen ifadeleri not et.
    description_lower = full_description.lower()

    if "no jamming" in description_lower or "without jamming" in description_lower:
        description_note = "DESCRIPTION_SAYS_NO_JAMMING"
    elif "jamming" in description_lower:
        description_note = "DESCRIPTION_MENTIONS_JAMMING"
    else:
        description_note = "NO_JAMMING_KEYWORD"

    label_rows.append({
        "category_folder": category,
        "scenario": folder,
        "info_attack_type": info_attack_type,
        "info_standardized_class": info_class,
        "json_attack_type": json_attack_type,
        "json_class": json_class,
        "label_status": label_status,
        "description_note": description_note,
        "description": full_description
    })

    # -----------------------------------------------------
    # 3. SALDIRI OLAYLARINI EŞLEŞTİR
    # -----------------------------------------------------

    common_start = parse_csv_time(row["common_start"])
    common_end = parse_csv_time(row["common_end"])

    events = get_attack_log(scenario_data)

    active_starts = {}
    scenario_unmatched_starts = []
    scenario_unmatched_ends = []

    for event in events:

        event_name = str(event.get("event", "")).strip()
        event_time = get_event_timestamp(event)

        if not event_name or pd.isna(event_time):
            continue

        event_lower = event_name.lower()

        is_start = bool(
            re.search(r"\b(started|start)\b", event_lower)
        )

        is_end = bool(
            re.search(r"\b(ended|end)\b", event_lower)
        )

        if not is_start and not is_end:
            continue

        key = normalize_event_key(event_name)

        if is_start:
            active_starts[key] = {
                "event": event_name,
                "time": event_time
            }

        elif is_end:

            if key not in active_starts:
                scenario_unmatched_ends.append(event_name)
                continue

            start_info = active_starts.pop(key)

            attack_start = start_info["time"]
            attack_end = event_time

            # Ters zaman kontrolü
            if attack_end < attack_start:
                scenario_unmatched_ends.append(
                    f"INVALID_TIME_ORDER: {event_name}"
                )
                continue

            overlap_start = max(attack_start, common_start)
            overlap_end = min(attack_end, common_end)

            overlaps = overlap_end > overlap_start

            if overlaps:
                overlap_seconds = (
                    overlap_end - overlap_start
                ).total_seconds()
            else:
                overlap_seconds = 0

            interval_rows.append({
                "category": category,
                "scenario": folder,
                "event": start_info["event"],
                "end_event": event_name,
                "attack_start": attack_start,
                "attack_end": attack_end,
                "data_start": common_start,
                "data_end": common_end,
                "overlap": overlaps,
                "overlap_seconds": overlap_seconds,
                "overlap_minutes": round(
                    overlap_seconds / 60, 2
                )
            })

    for key, start_info in active_starts.items():
        scenario_unmatched_starts.append(
            f"{start_info['event']} | {start_info['time']}"
        )

    # Eşleşmeyen olayları etiket raporuna ekle.
    unmatched_count = (
        len(scenario_unmatched_starts)
        + len(scenario_unmatched_ends)
    )

    label_rows[-1]["unmatched_event_count"] = unmatched_count
    label_rows[-1]["unmatched_starts"] = " || ".join(
        scenario_unmatched_starts
    )
    label_rows[-1]["unmatched_ends"] = " || ".join(
        scenario_unmatched_ends
    )


# ---------------------------------------------------------
# 4. RAPORLARI KAYDET
# ---------------------------------------------------------

labels_df = pd.DataFrame(label_rows)
intervals_df = pd.DataFrame(interval_rows)

labels_path = REPORT_DIR / "jammertest_final_label_audit.csv"
intervals_path = REPORT_DIR / "jammertest_final_attack_intervals.csv"

labels_df.to_csv(
    labels_path,
    index=False,
    encoding="utf-8-sig"
)

intervals_df.to_csv(
    intervals_path,
    index=False,
    encoding="utf-8-sig"
)


# ---------------------------------------------------------
# 5. ÖZET
# ---------------------------------------------------------

print("\n" + "=" * 75)
print("JAMMERTEST 2024 - BİRLEŞİK DENETİM SONUCU")
print("=" * 75)

print(f"\nDenetlenen senaryo sayısı: {len(labels_df)}")
print(f"Eşleştirilen saldırı aralığı sayısı: {len(intervals_df)}")

if not intervals_df.empty:
    print(
        "Veriyle örtüşen saldırı aralığı sayısı:",
        int(intervals_df["overlap"].sum())
    )

print("\nETİKET KARŞILAŞTIRMASI")
print("-" * 75)

print(
    labels_df[
        [
            "scenario",
            "info_standardized_class",
            "json_class",
            "label_status",
            "description_note",
            "unmatched_event_count"
        ]
    ].to_string(index=False)
)

print("\nETİKET DURUMU SAYILARI")
print("-" * 75)
print(labels_df["label_status"].value_counts(dropna=False).to_string())

print("\nEŞLEŞMEYEN OLAYLAR")
print("-" * 75)

unmatched_df = labels_df[
    labels_df["unmatched_event_count"] > 0
]

if unmatched_df.empty:
    print("Eşleşmeyen olay bulunmadı.")
else:
    for _, item in unmatched_df.iterrows():
        print(f"\nSenaryo: {item['scenario']}")

        if item["unmatched_starts"]:
            print("Eşleşmeyen başlangıç:", item["unmatched_starts"])

        if item["unmatched_ends"]:
            print("Eşleşmeyen bitiş:", item["unmatched_ends"])

print("\nOLUŞTURULAN RAPORLAR")
print("-" * 75)
print(labels_path)
print(intervals_path)

print("\nDenetim tamamlandı.")
print("=" * 75)