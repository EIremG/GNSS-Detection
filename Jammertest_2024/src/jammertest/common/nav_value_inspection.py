from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path("data/raw/zenodo_v3")
MODEL = pd.read_csv(
    "data/processed/model_ready/group_B_14_features.csv"
)

for scenario, part in MODEL.groupby("scenario", sort=True):
    folder = ROOT / Path(str(part["source_file"].iloc[0]))
    nav_path = folder.with_name("nav_pvt.csv")
    nav = pd.read_csv(nav_path)

    fix0 = nav["fixType"].eq(0)
    nums0 = nav["numSV"].eq(0)
    h_sentinel = np.isclose(nav["hAcc"], 4294967.295)
    t_sentinel = np.isclose(nav["tAcc"], 4294967.295)
    v_extreme = nav["vAcc"].abs().gt(1_000_000)

    if fix0.sum() or h_sentinel.sum() or t_sentinel.sum() or v_extreme.sum():
        print(f"\n{'='*65}\nSENARYO: {scenario}")
        print("fixType=0:", int(fix0.sum()))
        print("numSV=0:", int(nums0.sum()))
        print("fixType=0 ve numSV=0 birlikte:", int((fix0 & nums0).sum()))
        print("hAcc sentinel:", int(h_sentinel.sum()))
        print("tAcc sentinel:", int(t_sentinel.sum()))
        print("vAcc > 1 milyon:", int(v_extreme.sum()))
        print("fixType=0 ve hAcc sentinel:", int((fix0 & h_sentinel).sum()))
        print("fixType=0 ve tAcc sentinel:", int((fix0 & t_sentinel).sum()))
        print("fixType=0 ve vAcc aşırı:", int((fix0 & v_extreme).sum()))

        mask = fix0 | h_sentinel | t_sentinel | v_extreme
        cols = [
            "real_time", "iTOW", "fixType", "numSV",
            "gSpeed", "hAcc", "tAcc", "vAcc",
            "hMSL", "height", "sAcc"
        ]
        print("\nİlk 8 ilgili kayıt:")
        print(nav.loc[mask, cols].head(8).to_string(index=False))

    duplicates = nav[nav["iTOW"].duplicated(keep=False)]
    if not duplicates.empty:
        print(f"\nYİNELENEN iTOW KAYITLARI: {scenario}")
        print(duplicates[
            ["real_time", "iTOW", "fixType", "numSV",
             "gSpeed", "hAcc", "tAcc", "vAcc"]
        ].to_string(index=False))

print("\nKONTROL TAMAMLANDI. HAM VERİLER DEĞİŞTİRİLMEDİ.")
