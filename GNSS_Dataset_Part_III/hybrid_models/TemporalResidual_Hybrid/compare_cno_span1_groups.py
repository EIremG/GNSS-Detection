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

groups = [
    'SPOOFING_16',
    'SPOOFING_22',
    'SPOOFING_19',
    'SPOOFING_20',
    'SPOOFING_21'
]

df = df[df['event_group'].isin(groups)].copy()

print('\n1) OLAY GRUBU BAZINDA GENEL İSTATİSTİKLER')

summary = df.groupby('event_group')[features].agg(
    ['mean', 'median', 'std', 'min', 'max']
).round(2)

print(summary.to_string())

print('\n\n2) İLK VE SON DAKİKA KARŞILAŞTIRMASI')

for group, part in df.groupby('event_group'):

    part = part.sort_values('rawx_timestamp').copy()

    part['minute'] = (
        (part['rawx_timestamp'] - part['rawx_timestamp'].min())
        .dt.total_seconds() // 60
    ).astype(int)

    first = part[part['minute'] == part['minute'].min()][features].mean()
    last = part[part['minute'] == part['minute'].max()][features].mean()

    print(f'\n{group}')
    print('İlk dakika:')
    print(first.round(2).to_string())
    print('Son dakika:')
    print(last.round(2).to_string())
    print('Değişim (son - ilk):')
    print((last - first).round(2).to_string())

print('\n\n3) FOLD BİLGİSİ')
print(
    df.groupby(['event_group', 'cv_fold'])
      .size()
      .to_string()
)

print('\nAnaliz tamamlandı.')
