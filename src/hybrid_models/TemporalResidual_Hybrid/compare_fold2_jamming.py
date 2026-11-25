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
    'JAMMING_08',
    'JAMMING_09'
]

df = df[df['event_group'].isin(groups)].copy()

print('\nFOLD 2: SPOOFING VE JAMMING KARŞILAŞTIRMASI')

for group, part in df.groupby('event_group'):

    part = part.sort_values('rawx_timestamp').copy()

    part['minute'] = (
        (part['rawx_timestamp'] - part['rawx_timestamp'].min())
        .dt.total_seconds() // 60
    ).astype(int)

    print(f'\n{group} | Fold: {part["cv_fold"].iloc[0]} | Kayıt: {len(part)}')

    print('\nDakikalık ortalamalar:')
    print(
        part.groupby('minute')[features]
        .mean()
        .round(2)
        .to_string()
    )

    first = part[part['minute'] == part['minute'].min()][features].mean()
    last = part[part['minute'] == part['minute'].max()][features].mean()

    print('\nİlk-son dakika farkı:')
    print((last - first).round(2).to_string())

print('\nAnaliz tamamlandı.')
