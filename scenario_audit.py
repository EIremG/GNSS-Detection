from pathlib import Path
import json

ROOT = Path("data/raw/zenodo_v3")

for category in ["Jamming", "Jamming+Spoofing", "Spoofing"]:

    print("\n" + "=" * 90)
    print("KATEGORİ:", category)
    print("=" * 90)

    for path in sorted((ROOT / category).rglob("scenario.json")):

        data = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        params = data.get("attack_parameters", {})

        print("\nSenaryo:", data.get("scenario_id"))
        print("Tarih:", data.get("date"))
        print("Saldırı:", data.get("attack_type"))
        print("Alt saldırı:", params.get("attack_type"))
        print("Bant:", params.get("frequency_band"))
        print("Güç:", params.get("power_min"), "-", params.get("power_max"))
        print("Araç durumu:", params.get("Rover states",
              params.get("rover_states")))

        description = params.get("description", "")
        print("Açıklama:", description)

        print("Saldırı günlüğü:")
        for event in data.get("attack_log", []):
            print(" ", event.get("timestamp_utc"), "|", event.get("event"))

print("\nTÜM SENARYOLAR İNCELENDİ.")