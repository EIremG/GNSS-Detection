from pathlib import Path
import os
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = Path(
    os.environ.get(
        "GNSS_DATA_PATH",
        PROJECT_ROOT / "data" / "processed" / "GNSS_ANA_DENEY_4FOLD.csv"
    )
)

df = pd.read_csv(DATA_PATH)

features = [
    'span2_max',
    'span2_q3',
    'span2_median',
    'nav_cno_mean',
    'nav_sbas_used',
    'span1_max'
]

groups = [
    'SPOOFING_16', 'SPOOFING_22',
    'SPOOFING_19', 'SPOOFING_20', 'SPOOFING_21',
    'JAMMING_08', 'JAMMING_09'
]

for col in features:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(',', '.', regex=False),
        errors='coerce'
    )

result = df[df['event_group'].isin(groups)].groupby(
    'event_group'
)[features].agg(['mean', 'median', 'std'])

print(result.round(4).to_string())

result.to_csv(
    'fold2_feature_group_comparison.csv',
    encoding='utf-8-sig'
)

print('\nKaydedildi: fold2_feature_group_comparison.csv')
