
import torch
from trifuse_model import TriFuseCNNGRU

model = TriFuseCNNGRU()

# 8 örnek, 5 zaman adımı, 61 özellik
dummy_input = torch.randn(8, 5, 61)

output = model(dummy_input)

print("Girdi boyutu:", dummy_input.shape)
print("Model cikti boyutu:", output.shape)
print("Parametre sayisi:", sum(
    p.numel() for p in model.parameters()
))

assert output.shape == (8, 32)

print("\nModel mimarisi basariyla test edildi.")
