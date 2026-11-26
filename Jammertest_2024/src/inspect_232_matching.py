from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parents[1]
raw = root / "data" / "raw" / "zenodo_v3"
reports = root / "reports"

print("===== 2.3.2 İÇEREN TÜM MON YOLLARI =====")
for p in raw.rglob("mon_rf.csv"):
    parts = p.parts
    if any("2.3.2" in part for part in parts):
        print(p.relative_to(raw))
        print("Klasör adı:", p.parent.name)
        print()

print("===== KLASÖR ADI TAM OLARAK 2.3.2 =====")
exact = []
for p in raw.rglob("mon_rf.csv"):
    if p.parent.name.strip() == "2.3.2":
        exact.append(p)
        print(p.relative_to(raw))

print("\nTam eşleşen dosya sayısı:", len(exact))

print("\n===== 2.3.2 SALDIRI ARALIKLARI =====")
df = pd.read_csv(reports / "jammertest_final_attack_intervals.csv")
rows = df[df["scenario"].astype(str).str.strip() == "2.3.2"]
if rows.empty:
    print("2.3.2 için tam senaryo adıyla saldırı aralığı bulunamadı.")
else:
    print(rows.to_string(index=False))

print("\n===== ETİKET KAYDI =====")
labels = pd.read_csv(reports / "jammertest_final_label_audit.csv")
print(labels[labels["scenario"].astype(str).str.strip() == "2.3.2"].to_string(index=False))
