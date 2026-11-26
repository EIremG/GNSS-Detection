from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
REPORTS = ROOT / "reports"

print("\n" + "=" * 75)
print("GNSS PROJESİ - MODEL VERİ SETİ ÖNCESİ DOSYA DENETİMİ")
print("=" * 75)

# 1. Kaynak kod dosyaları
print("\n[1] SRC KLASÖRÜNDEKİ PYTHON DOSYALARI")
print("-" * 75)

keywords = [
    "attack", "interval", "dataset", "feature",
    "missing", "zero", "label", "model", "clean"
]

for path in sorted(SRC.glob("*.py")):
    try:
        content = path.read_text(encoding="utf-8", errors="ignore")
        matched = [word for word in keywords if word in content.lower()]
        print(f"\nDosya: {path.name}")
        print(f"İlgili anahtar kelimeler: {', '.join(matched) if matched else '-'}")
    except Exception as exc:
        print(f"{path.name}: okunamadı ({exc})")

# 2. Kritik raporların sütunları ve örnek kayıtları
print("\n\n[2] KRİTİK RAPORLARIN YAPISI")
print("-" * 75)

report_names = [
    "jammertest_final_attack_intervals.csv",
    "attack_event_record_audit_v2.csv",
    "attack_scenario_record_audit_v2.csv",
    "zero_length_record_audit.csv",
    "zero_length_attack_interval_check.csv",
    "missing_value_exact_details.csv",
]

for name in report_names:
    path = REPORTS / name
    print(f"\nRapor: {name}")

    if not path.exists():
        print("DURUM: Dosya bulunamadı.")
        continue

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            print("Sütunlar:", reader.fieldnames)

            for i, row in enumerate(reader):
                if i >= 2:
                    break
                print(f"Örnek {i+1}:")
                for key, value in row.items():
                    print(f"  {key}: {value}")
    except Exception as exc:
        print("Okuma hatası:", exc)

# 3. Önceden oluşturulmuş türetilmiş veri setleri
print("\n\n[3] MEVCUT VERİ SETİ ADAYLARI")
print("-" * 75)

for folder in [ROOT / "data", REPORTS]:
    if not folder.exists():
        continue

    print(f"\nKlasör: {folder}")

    for path in sorted(folder.rglob("*")):
        if not path.is_file():
            continue

        name = path.name.lower()
        if any(term in name for term in [
            "dataset", "model_ready", "model-ready",
            "attack_window", "cleaned", "training"
        ]):
            print(f"  {path.relative_to(ROOT)}")

print("\n\nDENETİM TAMAMLANDI.")
print("Bu işlem ham veri dosyalarını değiştirmedi.")
