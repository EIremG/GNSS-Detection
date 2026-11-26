import csv
from pathlib import Path
from collections import defaultdict

input_file = Path("reports/ablation_jamInd/ablation_oof_predictions.csv")
output_file = Path("reports/ablation_jamInd/svm_scenario_comparison.csv")

groups = {
    "Group_A_with_jamInd",
    "Group_A_without_jamInd",
    "Group_B_with_jamInd",
    "Group_B_without_jamInd",
}

predictions = {g: {} for g in groups}
scenario_stats = defaultdict(lambda: {"count": 0, "correct": 0})

print("SVM sonuçları okunuyor...")

with input_file.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)

    required = {
        "scenario", "source_record_index", "group",
        "model", "y_true", "y_pred", "correct"
    }
    missing = required - set(reader.fieldnames or [])

    if missing:
        raise ValueError(f"Eksik sütunlar: {sorted(missing)}")

    for row in reader:
        if row["model"].strip().upper() != "SVM":
            continue

        group = row["group"]
        if group not in groups:
            continue

        scenario = row["scenario"]
        record_index = row["source_record_index"]
        key = (scenario, record_index)

        if key in predictions[group]:
            raise ValueError(
                f"Tekrarlanan kayıt: {group}, {scenario}, {record_index}"
            )

        predictions[group][key] = (
            row["y_true"],
            row["y_pred"]
        )

        correct = row["correct"].strip().lower() in ("true", "1", "yes")
        scenario_stats[(scenario, group)]["count"] += 1
        scenario_stats[(scenario, group)]["correct"] += int(correct)

print("\n1. SVM TAHMİN EŞİTLİĞİ")

comparisons = [
    (
        "jamInd DAHİL",
        "Group_A_with_jamInd",
        "Group_B_with_jamInd"
    ),
    (
        "jamInd HARİÇ",
        "Group_A_without_jamInd",
        "Group_B_without_jamInd"
    ),
]

for title, group_a, group_b in comparisons:
    a = predictions[group_a]
    b = predictions[group_b]

    common = set(a) & set(b)
    only_a = len(set(a) - set(b))
    only_b = len(set(b) - set(a))

    true_mismatch = sum(a[k][0] != b[k][0] for k in common)
    prediction_diff = sum(a[k][1] != b[k][1] for k in common)

    print(f"\n{title}: Group A - Group B")
    print(f"Group A kayıt: {len(a)}")
    print(f"Group B kayıt: {len(b)}")
    print(f"Ortak kayıt: {len(common)}")
    print(f"Yalnız A'da bulunan: {only_a}")
    print(f"Yalnız B'de bulunan: {only_b}")
    print(f"Gerçek etiket farkı: {true_mismatch}")
    print(f"Farklı tahmin: {prediction_diff}")
    print(f"Aynı tahmin: {len(common) - prediction_diff}")

print("\n2. SENARYO BAZLI PERFORMANS")

scenario_names = sorted({scenario for scenario, group in scenario_stats})

output_rows = []

for scenario in scenario_names:
    row = {"scenario": scenario}

    for group in sorted(groups):
        stats = scenario_stats.get((scenario, group), {"count": 0, "correct": 0})
        count = stats["count"]
        accuracy = stats["correct"] / count if count else None

        row[group + "_records"] = count
        row[group + "_accuracy"] = accuracy

    for prefix in ("Group_A", "Group_B"):
        with_name = prefix + "_with_jamInd"
        without_name = prefix + "_without_jamInd"

        a = row[with_name + "_accuracy"]
        b = row[without_name + "_accuracy"]

        row[prefix + "_accuracy_delta"] = (
            b - a if a is not None and b is not None else None
        )

    output_rows.append(row)

for prefix in ("Group_A", "Group_B"):
    deltas = [
        row[prefix + "_accuracy_delta"]
        for row in output_rows
        if row[prefix + "_accuracy_delta"] is not None
    ]

    improved = sum(d > 1e-12 for d in deltas)
    unchanged = sum(abs(d) <= 1e-12 for d in deltas)
    worsened = sum(d < -1e-12 for d in deltas)

    print(f"\n{prefix} - jamInd çıkarılınca:")
    print(f"İyileşen senaryo: {improved}")
    print(f"Değişmeyen senaryo: {unchanged}")
    print(f"Kötüleşen senaryo: {worsened}")

print("\nSENARYO DETAYLARI")
for row in output_rows:
    print(
        f"{row['scenario']}: "
        f"A değişim={row['Group_A_accuracy_delta']}, "
        f"B değişim={row['Group_B_accuracy_delta']}"
    )

fieldnames = ["scenario"]
for group in sorted(groups):
    fieldnames.extend([group + "_records", group + "_accuracy"])
fieldnames.extend(["Group_A_accuracy_delta", "Group_B_accuracy_delta"])

with output_file.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(output_rows)

print(f"\nRapor kaydedildi: {output_file}")
print("\nABLASYON SON KONTROLLERİ TAMAMLANDI.")
