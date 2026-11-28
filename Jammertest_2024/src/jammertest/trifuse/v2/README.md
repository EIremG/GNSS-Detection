# TriFuse V2

TriFuse V2 is a multimodal deep learning architecture for GNSS interference classification.

## Classes
- JAMMING
- SPOOFING
- JAMMING+SPOOFING

## Modalities
- RF features (14)
- NAV-PVT features (13)

## Pipeline

1. Prepare aligned RF and NAV-PVT records:
   `python prepare_trifuse_v2_data.py`
2. Create temporal windows:
   `python create_trifuse_v2_windows.py`
3. Train and evaluate:
   `python train_trifuse_v2.py`

## Data

The pipeline expects the processed input file at:

`data/processed/model_ready/group_B_14_features.csv`

Generated intermediate datasets are stored in the local `data/` directory.

## Evaluation

The model uses an 18-fold Leave-One-Scenario-Out evaluation protocol.

See `results/` for aggregate metrics and experiment summaries.
