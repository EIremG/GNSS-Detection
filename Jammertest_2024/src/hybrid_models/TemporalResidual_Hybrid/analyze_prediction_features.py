from pathlib import Path
import os
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = Path(
    os.environ.get(
        "GNSS_DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "GNSS_ANA_DENEY_4FOLD.csv"
    )
)

data = pd.read_csv(DATA_PATH)

features = [
    'span2_max',
    'span2_q3',
    'span2_median',
    'nav_cno_mean',
    'span1_max',
    'span1_std',
    'span2_std'
]

for col in features:
    data[col] = pd.to_numeric(
        data[col].astype(str).str.replace(',', '.', regex=False),
        errors='coerce'
    )

pred = pd.read_csv(r'results\temporal_residual_predictions.csv')

groups = ['SPOOFING_16', 'SPOOFING_22']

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

        record = {
            'fold': int(w['cv_fold'].iloc[0]),
            'event_group': group,
            'start_time': w['rawx_timestamp'].iloc[0]
        }

        for col in features:
            record[col] = w[col].mean()

        windows.append(record)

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
        pred[['y_probability', 'y_predicted']].reset_index(drop=True)
    ],
    axis=1
)

result = result[result['event_group'].isin(groups)].copy()

result['minute'] = (
    result.groupby('event_group')['start_time']
    .transform(lambda s: (
        (s - s.min()).dt.total_seconds() // 60
    ).astype(int))
)

summary = result.groupby(
    ['event_group', 'minute']
)[['y_probability'] + features].mean().round(3)

print('\nDAKİKALIK ÖZELLİK VE TAHMİN KARŞILAŞTIRMASI')
print(summary.to_string())

result.to_csv(
    'prediction_feature_comparison.csv',
    index=False,
    encoding='utf-8-sig'
)

print('\nDosya kaydedildi: prediction_feature_comparison.csv')
