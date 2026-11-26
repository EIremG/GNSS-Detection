from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
RAW = ROOT / "data" / "raw"

files = [
    "attack_window_feature_quality.csv",
    "attack_window_class_feature_summary.csv",
    "attack_window_scenario_feature_summary.csv",
    "attack_event_record_audit_v2.csv",
    "attack_scenario_record_audit_v2.csv",
    "jammertest_final_attack_intervals.csv",
    "jammertest_final_label_audit.csv",
]

print("\n========== RAPOR DOSYASI DENETİMİ ==========")

for name in files:
    path = REPORTS / name
    print(f"\n--- {name} ---")
    if not path.exists():
        print("DOSYA BULUNAMADI")
        continue

    try:
        df = pd.read_csv(path, nrows=5)
        print("Sütunlar:", list(df.columns))
        print("İlk kayıtlar:")
        print(df.head(3).to_string(index=False))
    except Exception as exc:
        print("Okuma hatası:", repr(exc))

print("\n========== MON DOSYASI DENETİMİ ==========")

mon_files = list(RAW.rglob("mon_rf.csv"))
print("Bulunan mon_rf.csv sayısı:", len(mon_files))

for path in mon_files[:3]:
    print(f"\nDosya: {path}")
    try:
        df = pd.read_csv(path, nrows=3)
        print("Sütunlar:", list(df.columns))
        print(df.head(2).to_string(index=False))
    except Exception as exc:
        print("Okuma hatası:", repr(exc))

print("\nDenetim tamamlandı. Hiçbir dosya değiştirilmedi.")
