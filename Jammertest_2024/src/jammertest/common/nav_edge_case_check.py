from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("data/raw/zenodo_v3")
MODEL = pd.read_csv("data/processed/model_ready/group_B_14_features.csv")

for scenario in ["1.11.8", "2.3.10,2.3.11"]:
    part = MODEL[MODEL["scenario"] == scenario]
    folder = ROOT / Path(str(part["source_file"].iloc[0]))
    nav = pd.read_csv(folder.with_name("nav_pvt.csv"))

    print(f"\n===== {scenario} =====")

    if scenario == "1.11.8":
        h = np.isclose(nav["hAcc"], 4294967.295)
        t = np.isclose(nav["tAcc"], 4294967.295)
        v = nav["vAcc"].abs() > 1_000_000

        print("tAcc sentinel olup fixType=0 olmayan:")
        print(nav.loc[t & nav["fixType"].ne(0)].to_string(index=False))

        print("\nvAcc aşırı değerli kayıtlar:")
        print(nav.loc[v, [
            "real_time", "iTOW", "fixType", "numSV",
            "hAcc", "tAcc", "vAcc"
        ]].to_string(index=False))

        print("\nhAcc/tAcc/vAcc işaretlerinin kesişimi:")
        print({
            "hAcc": int(h.sum()),
            "tAcc": int(t.sum()),
            "vAcc": int(v.sum()),
            "üçü_birden": int((h & t & v).sum()),
            "hAcc_ve_tAcc": int((h & t).sum()),
            "tAcc_ve_vAcc": int((t & v).sum())
        })

    else:
        dup = nav[nav["iTOW"].duplicated(keep=False)]
        print("Yinelenen anahtarların tam kayıtları:")
        print(dup.to_string(index=False))

print("\nİNCELEME TAMAMLANDI; DOSYALAR DEĞİŞTİRİLMEDİ.")
