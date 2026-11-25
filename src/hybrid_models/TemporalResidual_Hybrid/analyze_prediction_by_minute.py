from pathlib import Path
import os
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = Path(
    os.environ.get(
        "GNSS_DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "GNSS_ANA_DENEY_4FOLD.csv"
    )
)

data = pd.read_csv(DATA_PATH)

pred = pd.read_csv(
    r'results\temporal_residual_predictions.csv'
)

groups = [
    'SPOOFING_16',
    'SPOOFING_22',
    'SPOOFING_19',
    'SPOOFING_20',
    'SPOOFING_21'
]

# Eğitim kodundaki pencere sıralamasını aynen oluştur
data['row_index'] = np.arange(len(data))

ordered = data.sort_values(
    ['event_group', 'rawx_timestamp'],
    kind='mergesort'
)

windows = []

for group in pd.unique(ordered['event_group']):

    g = ordered[ordered['event_group'] == group]
    indices = g.index.to_numpy()

    for start in range(0, len(indices) - 4, 2):

        w = data.loc[indices[start:start+5]]

        windows.append({
            'fold': int(w['cv_fold'].iloc[0]),
            'event_group': group,
            'start_time': w['rawx_timestamp'].iloc[0],
            'end_time': w['rawx_timestamp'].iloc[-1]
        })

meta = pd.DataFrame(windows)

meta = pd.concat(
    [meta[meta['fold'] == f] for f in [1, 2, 3, 4]],
    ignore_index=True
)

if len(meta) != len(pred):
    raise ValueError('Pencere sayısı eşleşmiyor!')

if not (
    (meta['fold'].to_numpy() == pred['fold'].to_numpy()).all()
    and
    (meta['event_group'].to_numpy() == pred['event_group'].to_numpy()).all()
):
    raise ValueError('Tahmin sıralaması eşleşmiyor!')

result = pd.concat(
    [
        meta.reset_index(drop=True),
        pred[['y_true', 'y_probability', 'y_predicted']].reset_index(drop=True)
    ],
    axis=1
)

result = result[result['event_group'].isin(groups)].copy()

for group, part in result.groupby('event_group'):

    part = part.sort_values('start_time').copy()

    part['minute'] = (
        (part['start_time'] - part['start_time'].min())
        .dt.total_seconds() // 60
    ).astype(int)

    summary = part.groupby('minute').agg(
        windows=('y_probability', 'size'),
        mean_probability=('y_probability', 'mean'),
        median_probability=('y_probability', 'median'),
        jamming_percent=('y_predicted', lambda x: 100 * (x == 1).mean())
    )

    print('\n', group)
    print(summary.round(4).to_string())

result.to_csv(
    'temporal_prediction_by_minute.csv',
    index=False,
    encoding='utf-8-sig'
)

print('\nKaydedildi: temporal_prediction_by_minute.csv')
