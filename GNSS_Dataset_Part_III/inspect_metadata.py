from pathlib import Path
import json

ROOT = Path("data/raw/zenodo_v3")

SAMPLES = {
    "Jamming": "1.10.4",
    "Jamming+Spoofing": "2.6.2",
    "Spoofing": "2.2.3,2.3.3",
}

for category, scenario in SAMPLES.items():

    print("\n" + "=" * 90)
    print("KATEGORİ:", category)
    print("SENARYO:", scenario)
    print("=" * 90)

    matches = [
        p for p in (ROOT / category).rglob("scenario.json")
        if p.parent.name == scenario
    ]

    if not matches:
        print("Senaryo dosyası bulunamadı.")
        continue

    folder = matches[0].parent

    info_file = folder / "info.txt"
    json_file = folder / "scenario.json"

    print("\n--- INFO.TXT ---")

    if info_file.exists():
        print(info_file.read_text(encoding="utf-8", errors="replace"))
    else:
        print("info.txt bulunamadı.")

    print("\n--- SCENARIO.JSON ---")

    data = json.loads(json_file.read_text(encoding="utf-8-sig"))
    print(json.dumps(data, indent=2, ensure_ascii=False))

print("\nMETADATA İNCELEMESİ TAMAMLANDI.")