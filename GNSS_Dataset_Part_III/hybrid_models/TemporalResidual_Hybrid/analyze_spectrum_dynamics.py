from pathlib import Path
import os
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_ROOT = PROJECT_ROOT.parent

DATA_PATH = Path(
    os.environ.get(
        "GNSS_DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "GNSS_ANA_DENEY_4FOLD.csv"
    )
)

SPECTRUM_PATH = RESEARCH_ROOT / "mon_span_spektrum_detay.csv"

df = pd.read_csv(SPECTRUM_PATH)
df['start_time'] = pd.to_datetime(df['start_time'])

cols = [f'spectrum_{i:03d}' for i in range(1, 257)]

for c in cols:
    df[c] = pd.to_numeric(
        df[c].astype(str).str.replace(',', '.', regex=False),
        errors='coerce'
    )

data = pd.read_csv(DATA_PATH)

data['rawx_timestamp'] = pd.to_datetime(data['rawx_timestamp'])

mapping = data[
    ['rawx_timestamp', 'event_group']
].drop_duplicates('rawx_timestamp')

df = df.merge(
    mapping,
    left_on='start_time',
    right_on='rawx_timestamp',
    how='inner'
)

groups = [
    'SPOOFING_16', 'SPOOFING_22',
    'SPOOFING_19', 'SPOOFING_20', 'SPOOFING_21',
    'JAMMING_06', 'JAMMING_07',
    'JAMMING_08', 'JAMMING_09'
]

results = []

for group in groups:
    for block in [1, 2]:

        part = df[
            (df['event_group'] == group) &
            (df['block'] == block)
        ].sort_values('start_time')

        if len(part) < 2:
            continue

        X = part[cols].to_numpy(dtype=float)

        row_mean = np.nanmean(X, axis=1)
        row_std = np.nanstd(X, axis=1)

        temporal_std = np.nanmean(
            np.nanstd(X, axis=0)
        )

        consecutive_diff = np.nanmean(
            np.abs(np.diff(X, axis=0))
        )

        results.append({
            'event_group': group,
            'block': block,
            'records': len(part),
            'mean_spectrum': np.nanmean(X),
            'temporal_std': temporal_std,
            'instant_spread': np.nanmean(row_std),
            'mean_level_std': np.nanstd(row_mean),
            'consecutive_diff': consecutive_diff
        })

out = pd.DataFrame(results)

print('\nSPEKTRUM ZAMANSAL DAVRANIŞ KARŞILAŞTIRMASI')
print(out.round(4).to_string(index=False))

out.to_csv(
    'spectrum_temporal_dynamics.csv',
    index=False,
    encoding='utf-8-sig'
)

print('\nKaydedildi: spectrum_temporal_dynamics.csv')
