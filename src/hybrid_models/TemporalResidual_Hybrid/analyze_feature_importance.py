
from pathlib import Path
import numpy as np
import pandas as pd
import torch

BASE_DIR = Path(__file__).resolve().parent

model_files = sorted((BASE_DIR / "results").glob("temporal_model_fold_*.pth"))

print("\nTEMPORAL MODEL DOSYALARI")
for file in model_files:
    print(file.name)

for fold in [2]:
    model_path = BASE_DIR / "results" / f"temporal_model_fold_{fold}.pth"

    checkpoint = torch.load(
        model_path,
        map_location="cpu",
        weights_only=False
    )

    print("\n" + "=" * 55)
    print("FOLD", fold)
    print("Checkpoint tipi:", type(checkpoint))

    if isinstance(checkpoint, dict):
        print("Checkpoint anahtarları:")
        print(list(checkpoint.keys()))

        if "feature_importances_" in checkpoint:
            print("Feature importance bulundu.")
        else:
            print(
                "Doğrudan LightGBM önemleri checkpoint içinde yok."
            )

print("\nKontrol tamamlandı.")
