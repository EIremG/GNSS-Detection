
from pathlib import Path
import csv
from collections import Counter

ROOT = Path("data/raw/zenodo_v3")
CATEGORIES = ["Jamming", "Jamming+Spoofing", "Spoofing"]

for category in CATEGORIES:
    print("\n" + "=" * 90)
    print("KATEGORİ:", category)
    print("=" * 90)

    for path in sorted((ROOT / category).rglob("rinex.csv")):
        print(f"\nSenaryo: {path.parent.name}")

        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader)

            counts = Counter()
            examples = []

            for line_number, row in enumerate(reader, start=2):
                counts[len(row)] += 1

                if len(row) != len(header) and len(examples) < 3:
                    examples.append((line_number, row))

        print("Başlık sütun sayısı:", len(header))
        print("Satır sütun sayıları:", dict(counts))

        if examples:
            print("Sütun sayısı farklı olan ilk satırlar:")
            for line_number, row in examples:
                print(f"\nSatır {line_number} | Alan sayısı: {len(row)}")
                print(row)
        else:
            print("Bütün satırlar başlıkla aynı sayıda alana sahip.")

print("\nHAM CSV YAPISI İNCELEMESİ TAMAMLANDI.")
