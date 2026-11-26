
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path("data/raw/zenodo_v3")

files = list(ROOT.rglob("mon_rf.csv"))
file = next(f for f in files if f.parent.name == "1.10.4")

df = pd.read_csv(file)

df["real_time"] = pd.to_datetime(
    df["real_time"], errors="coerce"
)

df = df.sort_values("real_time")

print("Kayıt sayısı:", len(df))
print("Zaman aralığı:")
print(df["real_time"].min(), "->", df["real_time"].max())

fig, axes = plt.subplots(2, 1, figsize=(12, 7))

for col, ax in zip(
    ["jamInd_01", "jamInd_02"], axes
):
    ax.plot(df["real_time"], df[col])
    ax.set_title(col)
    ax.set_ylabel("Değer")
    ax.grid(True)

plt.tight_layout()

Path("reports").mkdir(exist_ok=True)
plt.savefig("reports/jamind_1104.png", dpi=150)
plt.show()
