
from pathlib import Path
import json
import pandas as pd

ROOT = Path("data/raw/zenodo_v3")
OUT = Path("reports")
OUT.mkdir(exist_ok=True)

if not ROOT.exists():
    raise FileNotFoundError(f"Klasör bulunamadı: {ROOT.resolve()}")

rows = []

def walk_json(obj, prefix=""):
    found = []

    if isinstance(obj, dict):
        for key, value in obj.items():
            path = f"{prefix}.{key}" if prefix else key
            found.extend(walk_json(value, path))

    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            found.extend(walk_json(value, f"{prefix}[{i}]"))

    elif isinstance(obj, str):
        found.append((prefix, obj))

    return found


# Bütün alt klasörlerdeki scenario.json dosyalarını bul.
json_files = list(ROOT.rglob("scenario.json"))

print("Bulunan scenario.json sayısı:", len(json_files))

for json_path in json_files:

    scenario_dir = json_path.parent
    info_path = scenario_dir / "info.txt"

    try:
        data = json.loads(
            json_path.read_text(
                encoding="utf-8-sig"
            )
        )
    except Exception as exc:
        print("JSON ERROR:", json_path, exc)
        continue

    info = ""
    if info_path.exists():
        info = info_path.read_text(
            encoding="utf-8-sig",
            errors="replace"
        )

    text_fields = walk_json(data)

    relevant_fields = [
        f"{key} = {value}"
        for key, value in text_fields
        if any(word in key.lower() for word in [
            "description", "scenario", "attack_type",
            "frequency", "spoof", "jam", "sub"
        ])
    ]

    attack_log = data.get("attack_log", [])

    log_text = []

    if isinstance(attack_log, list):
        for event in attack_log:
            log_text.append(
                f"{event.get('timestamp_utc', '')} | "
                f"{event.get('event', '')}"
            )

    rows.append({
        "scenario_folder": scenario_dir.name,
        "relative_path": str(scenario_dir.relative_to(ROOT)),
        "json_top_level_keys": " | ".join(data.keys()),
        "info_txt": info,
        "json_relevant_fields": "\n".join(relevant_fields),
        "attack_log": "\n".join(log_text)
    })


if not rows:
    print("\nHİÇ SENARYO BULUNAMADI.")
    print("ROOT:", ROOT.resolve())
    print("İlk alt klasörler:")

    for item in list(ROOT.iterdir())[:20]:
        print(item)

    raise SystemExit(1)


df = pd.DataFrame(rows)

output = OUT / "jammertest_metadata_deep_audit.csv"

df.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("\nSenaryo sayısı:", len(df))
print("Rapor:", output)

print("\nİLGİLİ METADATA ÖZETİ")

for _, row in df.iterrows():
    print("\n" + "=" * 70)
    print("KLASÖR:", row["scenario_folder"])
    print("YOL:", row["relative_path"])
    print("JSON ALANLARI:", row["json_top_level_keys"])
    print(row["json_relevant_fields"])
    print("ATTACK LOG:")
    print(row["attack_log"])

print("\nDenetim tamamlandı.")
