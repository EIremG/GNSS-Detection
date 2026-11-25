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
df = pd.read_csv(DATA_PATH)

df['rawx_timestamp'] = pd.to_datetime(df['rawx_timestamp'])

features = ['nav_cno_mean', 'span1_max', 'span1_std']

for col in features:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(',', '.', regex=False),
        errors='coerce'
    )

pred = pd.read_csv(Path(__file__).resolve().parent / "results" / "temporal_residual_predictions.csv")

group = 'SPOOFING_16'
part = df[df['event_group'] == group].sort_values(
    'rawx_timestamp',
    kind='mergesort'
)

windows = []

indices = part.index.to_numpy()

for start in range(0, len(indices) - 4, 2):
    w = df.loc[indices[start:start+5]]

    record = {
        'fold': int(w['cv_fold'].iloc[0]),
        'event_group': group,
        'start_time': w['rawx_timestamp'].iloc[0],
        'end_time': w['rawx_timestamp'].iloc[-1]
    }

    for col in features:
        record[col] = w[col].mean()

    windows.append(record)

meta = pd.DataFrame(windows)

# Tahmin dosyasındaki SPOOFING_16 pencerelerini bul
p = pred[
    (pred['event_group'] == group) &
    (pred['fold'] == 2)
].reset_index(drop=True)

if len(meta) != len(p):
    raise ValueError(
        f'Pencere sayısı uyuşmuyor: {len(meta)} / {len(p)}'
    )

if not (meta['fold'].to_numpy() == p['fold'].to_numpy()).all():
    raise ValueError('Fold sıralaması uyuşmuyor!')

result = pd.concat(
    [
        meta.reset_index(drop=True),
        p[['y_probability', 'y_predicted']].reset_index(drop=True)
    ],
    axis=1
)

origin = result['start_time'].min()

result['elapsed_seconds'] = (
    result['start_time'] - origin
).dt.total_seconds()

# 2:30–4:30 aralığı
result = result[
    (result['elapsed_seconds'] >= 150) &
    (result['elapsed_seconds'] <= 270)
].copy()

result['elapsed_time'] = result['elapsed_seconds'].apply(
    lambda x: f'{int(x//60):02d}:{int(x%60):02d}'
)

columns = [
    'elapsed_time',
    'y_probability',
    'y_predicted',
    'nav_cno_mean',
    'span1_max',
    'span1_std'
]

print('\nSPOOFING_16 - 02:30 / 04:30 PENCERE ANALİZİ')
print(result[columns].round(4).to_string(index=False))

result.to_csv(
    'spoofing16_transition_detail.csv',
    index=False,
    encoding='utf-8-sig'
)

print('\nKaydedildi: spoofing16_transition_detail.csv')
print('Toplam pencere:', len(result))
