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
RESEARCH_ROOT = PROJECT_ROOT.parent
SPECTRUM_PATH = RESEARCH_ROOT / "mon_span_spektrum_detay.csv"
BASE = DATA_PATH
DETAIL = SPECTRUM_PATH

print("Ana veri okunuyor...")
data = pd.read_csv(BASE)
data['rawx_timestamp'] = pd.to_datetime(data['rawx_timestamp'])

print("Spektrum verisi okunuyor...")
detail = pd.read_csv(DETAIL)

detail['start_time'] = pd.to_datetime(detail['start_time'])

spectrum_cols = [f'spectrum_{i:03d}' for i in range(1, 257)]

for col in spectrum_cols:
    detail[col] = pd.to_numeric(
        detail[col].astype(str).str.replace(',', '.', regex=False),
        errors='coerce'
    )

# Ana veriden zaman -> olay grubu eşleştirmesi
mapping = data[['rawx_timestamp', 'event_group', 'final_class']].drop_duplicates(
    'rawx_timestamp'
)

detail = detail.merge(
    mapping,
    left_on='start_time',
    right_on='rawx_timestamp',
    how='inner'
)

print("Eşleşen spektrum kayıtları:", len(detail))

groups = [
    'SPOOFING_16', 'SPOOFING_22',
    'SPOOFING_19', 'SPOOFING_20', 'SPOOFING_21',
    'JAMMING_08', 'JAMMING_09',
    'JAMMING_06', 'JAMMING_07'
]

# Her grup ve blok için 256 binin ortalama profili
profiles = {}

for group in groups:
    for block in [1, 2]:
        part = detail[
            (detail['event_group'] == group) &
            (detail['block'] == block)
        ]

        if len(part) == 0:
            continue

        profiles[(group, block)] = part[spectrum_cols].mean().to_numpy()

        print(
            f'{group:12s} Block {block}: '
            f'{len(part):4d} kayıt, '
            f'ortalama spektrum={np.nanmean(profiles[(group, block)]):.3f}'
        )

def similarity(a, b):
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]

    if len(a) < 2:
        return np.nan, np.nan

    corr = np.corrcoef(a, b)[0, 1]

    denom = np.linalg.norm(a) * np.linalg.norm(b)
    cosine = np.dot(a, b) / denom if denom else np.nan

    return corr, cosine

print('\nŞÜPHELİ SPOOFING GRUPLARININ JAMMING İLE BENZERLİĞİ')

for suspicious in ['SPOOFING_16', 'SPOOFING_22']:
    for block in [1, 2]:
        a = profiles.get((suspicious, block))

        if a is None:
            continue

        print(f'\n{suspicious} - Block {block}')

        for other in [
            'JAMMING_08', 'JAMMING_09',
            'JAMMING_06', 'JAMMING_07',
            'SPOOFING_19', 'SPOOFING_20', 'SPOOFING_21'
        ]:
            b = profiles.get((other, block))

            if b is None:
                continue

            corr, cosine = similarity(a, b)

            print(
                f'{other:12s} '
                f'Korelasyon={corr:.4f} '
                f'Cosine={cosine:.4f}'
            )

print('\nAnaliz tamamlandı.')
