from pathlib import Path
import os
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_ROOT = PROJECT_ROOT.parent
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = Path(
    os.environ.get(
        "GNSS_DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "GNSS_ANA_DENEY_4FOLD.csv"
    )
)

SPECTRUM_PATH = RESEARCH_ROOT / "mon_span_spektrum_detay.csv"

data = pd.read_csv(DATA_PATH)

spec = pd.read_csv(
    SPECTRUM_PATH,
    usecols=['start_time', 'block', 'pga']
)

pred = pd.read_csv(
    BASE_DIR / "results" / "temporal_residual_predictions.csv"
)
# PGA verisini iki bloğa ayır
spec['timestamp'] = pd.to_datetime(spec['start_time'])

pga = spec.pivot(
    index='timestamp',
    columns='block',
    values='pga'
).rename(columns={
    1: 'pga_block1',
    2: 'pga_block2'
})

# Ana veri zamanları
data['rawx_timestamp'] = pd.to_datetime(
    data['rawx_timestamp']
)

data['y'] = data['final_class'].map({
    'SPOOFING': 0,
    'JAMMING': 1
})

# Her ham kayda PGA ekle
data['pga_block1'] = data['rawx_timestamp'].map(
    pga['pga_block1']
)
data['pga_block2'] = data['rawx_timestamp'].map(
    pga['pga_block2']
)

# Eğitim kodundaki sıralama
order = data.copy()
order['row_index'] = np.arange(len(order))

order = order.sort_values(
    ['event_group', 'rawx_timestamp'],
    kind='mergesort'
)

windows = []

# Her olay grubu için 5 saniyelik pencereler
for group in pd.unique(order['event_group']):

    g = order[order['event_group'] == group]
    indices = g.index.to_numpy()

    if len(indices) < 5:
        continue

    for start in range(0, len(indices) - 4, 2):

        w = data.loc[indices[start:start+5]]

        windows.append({
            'fold': int(w['cv_fold'].iloc[0]),
            'event_group': group,
            'y_true': int(w['y'].iloc[0]),
            'start_time': w['rawx_timestamp'].iloc[0],
            'end_time': w['rawx_timestamp'].iloc[-1],
            'pga1_mean': w['pga_block1'].mean(),
            'pga2_mean': w['pga_block2'].mean(),
            'pga1_max': w['pga_block1'].max(),
            'pga2_max': w['pga_block2'].max()
        })

meta = pd.DataFrame(windows)

# Eğitim kodunda tahminler önce fold 1, sonra 2, 3, 4 olarak kaydediliyor.
meta = pd.concat(
    [meta[meta['fold'] == f] for f in [1, 2, 3, 4]],
    ignore_index=True
)

print('Pencere sayısı:', len(meta))
print('Tahmin sayısı:', len(pred))

# Tahmin-pencere sıralamasını doğrula
checks = (
    (meta['fold'].to_numpy() == pred['fold'].to_numpy()) &
    (meta['event_group'].to_numpy() == pred['event_group'].to_numpy()) &
    (meta['y_true'].to_numpy() == pred['y_true'].to_numpy())
)

print('Tam eşleşen kayıt oranı:', checks.mean())

if not checks.all():
    print('UYARI: Sıralama doğrulanamadı. PGA analizi yapılmadı.')
    raise SystemExit

result = pd.concat(
    [meta.reset_index(drop=True), pred[
        ['y_probability', 'y_predicted']
    ].reset_index(drop=True)],
    axis=1
)

# Fold 2 yanlış pozitifleri
fp = result[
    (result['fold'] == 2) &
    (result['y_true'] == 0) &
    (result['y_predicted'] == 1)
]

print('\nFOLD 2 YANLIŞ POZİTİFLER:', len(fp))

print('\nYANLIŞ POZİTİF GRUPLAR:')
print(
    fp.groupby('event_group').agg(
        pencere_sayisi=('y_probability', 'size'),
        ort_jamming_olasiligi=('y_probability', 'mean'),
        ort_pga1=('pga1_mean', 'mean'),
        ort_pga2=('pga2_mean', 'mean'),
        ilk_zaman=('start_time', 'min'),
        son_zaman=('end_time', 'max')
    ).round(4).to_string()
)

print('\nFOLD 2 TÜM SPOOFING GRUPLARI:')
print(
    result[
        (result['fold'] == 2) &
        (result['y_true'] == 0)
    ].groupby('event_group').agg(
        pencere_sayisi=('y_probability', 'size'),
        ort_jamming_olasiligi=('y_probability', 'mean'),
        ort_pga1=('pga1_mean', 'mean'),
        ort_pga2=('pga2_mean', 'mean')
    ).round(4).to_string()
)

result.to_csv(
    'fold2_pga_window_analysis.csv',
    index=False,
    encoding='utf-8-sig'
)

print('\nAnaliz kaydedildi: fold2_pga_window_analysis.csv')
