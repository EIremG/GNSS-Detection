from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports" / "model_results"

files = [
    "loso_overall_metrics.csv",
    "loso_class_metrics.csv",
    "loso_confusion_matrices.csv"
]

for filename in files:
    path = REPORTS / filename

    print("\n" + "=" * 80)
    print(filename)
    print("=" * 80)

    if not path.exists():
        print("DOSYA BULUNAMADI:", path)
        continue

    df = pd.read_csv(path)

    print("\nSütunlar:")
    print(df.columns.tolist())

    print("\nKayıt sayısı:", len(df))

    print("\nİçerik:")
    print(df.to_string(index=False))

# --------------------------------------------------
# OOF TAHMİNLERİNİN SINIF DAĞILIMI
# --------------------------------------------------

path = REPORTS / "loso_oof_predictions.csv"

print("\n" + "=" * 80)
print("OOF TAHMİN DAĞILIMI")
print("=" * 80)

if path.exists():
    df = pd.read_csv(path)

    print("\nSütunlar:")
    print(df.columns.tolist())

    possible_true = ["true_class", "y_true", "actual_class", "class"]
    possible_pred = ["predicted_class", "y_pred", "prediction", "pred_class"]

    true_col = next((c for c in possible_true if c in df.columns), None)
    pred_col = next((c for c in possible_pred if c in df.columns), None)

    if true_col and pred_col:
        print("\nGerçek sınıf dağılımı:")
        print(df[true_col].value_counts().to_string())

        print("\nTahmin edilen sınıf dağılımı:")
        print(df[pred_col].value_counts().to_string())

        print("\nGerçek / tahmin çapraz tablosu:")
        print(pd.crosstab(
            df[true_col],
            df[pred_col],
            rownames=["Gerçek"],
            colnames=["Tahmin"],
            dropna=False
        ).to_string())
    else:
        print("\nTahmin sütunları otomatik belirlenemedi.")
        print(df.head(10).to_string(index=False))
else:
    print("OOF tahmin dosyası bulunamadı.")

print("\nİNCELEME TAMAMLANDI. Dosyalarda değişiklik yapılmadı.")
