from pathlib import Path
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data" / "raw" / "zenodo_v3"
OUT = PROJECT / "reports" / "nav_pvt_inventory.txt"

allowed = {"Jamming", "Spoofing", "Jamming+Spoofing"}
files = [
    p for p in RAW.rglob("nav_pvt.csv")
    if p.relative_to(RAW).parts[0] in allowed
]

lines = []
lines.append(f"NAV DOSYA SAYISI: {len(files)}")
lines.append("=" * 100)

for path in sorted(files):
    rel = path.relative_to(PROJECT)

    lines.append(f"\nDOSYA: {rel}")

    try:
        sample = pd.read_csv(path, nrows=3, low_memory=False)
        lines.append(f"SUTUNLAR ({len(sample.columns)}):")
        lines.append(", ".join(map(str, sample.columns)))

        lines.append("\nORNEK KAYITLAR:")
        lines.append(sample.to_string(index=False))

        row_count = 0
        for chunk in pd.read_csv(path, chunksize=100000, low_memory=False):
            row_count += len(chunk)

        lines.append(f"\nTOPLAM KAYIT: {row_count}")

        relevant = [
            str(c) for c in sample.columns
            if any(k in str(c).lower() for k in [
                "time", "tow", "pr", "pseudo", "res", "range",
                "sat", "gnss", "lat", "lon", "height"
            ])
        ]
        lines.append("ILGILI ADAY SUTUNLAR: " + ", ".join(relevant))

    except Exception as e:
        lines.append(f"HATA: {type(e).__name__}: {e}")

    lines.append("-" * 100)

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines), encoding="utf-8")

print("\n".join(lines))
print(f"\nRAPOR: {OUT}")
