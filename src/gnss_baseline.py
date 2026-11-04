from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


# --------------------------------------------------
# 1. DOSYA YOLLARI
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "GNSS_15_birlesik.csv"
EVENT_FILE = BASE_DIR / "saldiri_zaman_cizelgesi.csv"

REPORT_DIR = BASE_DIR / "GNSS-Detection" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. VERİLERİ OKU
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)
events = pd.read_csv(EVENT_FILE)

df["time"] = pd.to_datetime(df["NAV_PVT_start_time"])
events["start_time"] = pd.to_datetime(events["start_time"])
events["end_time"] = pd.to_datetime(events["end_time"])


# --------------------------------------------------
# 3. SALDIRI ETİKETLERİNİ OLUŞTUR
# --------------------------------------------------

attack_mask = pd.Series(False, index=df.index)

spoofing_events = events[
    events["attack_type"].str.lower() == "spoofing"
]

for event in spoofing_events.itertuples():
    attack_mask |= df["time"].between(
        event.start_time,
        event.end_time,
        inclusive="both"
    )

df["label"] = np.where(attack_mask, "spoofing", "clean")

print("\nEtiket dağılımı:")
print(df["label"].value_counts())


# --------------------------------------------------
# 4. ÖZELLİKLERİ SEÇ
# --------------------------------------------------

excluded_columns = [
    "label",
    "time",
    "iTOW",
    "NAV_PVT_year",
    "NAV_PVT_month",
    "NAV_PVT_day",
    "NAV_PVT_hour",
    "NAV_PVT_min",
    "NAV_PVT_second",
    "NAV_PVT_nano"
]

# Sayısal ve boolean sütunları al
X = df.select_dtypes(include=["number", "bool"]).copy()

# Zaman ve kimlik bilgilerini çıkar
X = X.drop(
    columns=excluded_columns,
    errors="ignore"
)

# Tamamen boş veya sabit sütunları çıkar
X = X.loc[:, X.nunique(dropna=True) > 1]

y = df["label"].map({
    "clean": 0,
    "spoofing": 1
})

print("\nKullanılan özellik sayısı:", X.shape[1])
print("Kayıt sayısı:", len(X))


# --------------------------------------------------
# 5. KRONOLOJİK EĞİTİM / TEST AYRIMI
# --------------------------------------------------

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nEğitim kayıtları:", len(X_train))
print("Test kayıtları:", len(X_test))

print("\nEğitim etiketleri:")
print(y_train.value_counts())

print("\nTest etiketleri:")
print(y_test.value_counts())


# --------------------------------------------------
# 6. MODELLERİ TANIMLA
# --------------------------------------------------

models = {
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),

    "SVM": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced"
        ))
    ]),

    "XGBoost": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1
        ))
    ])
}


# --------------------------------------------------
# 7. EĞİTİM VE DEĞERLENDİRME
# --------------------------------------------------

results = []

for name, model in models.items():

    print("\n" + "=" * 50)
    print(name, "eğitiliyor...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    
    # --------------------------------------------------
    # DAKİKALIK TAHMİN VE HATA ANALİZİ
    # --------------------------------------------------

    prediction_df = pd.DataFrame({
        "record_index": y_test.index,
        "time": df.loc[y_test.index, "time"].values,
        "actual_label": y_test.map({
            0: "clean",
            1: "spoofing"
        }).values,
        "predicted_label": pd.Series(
            predictions,
            index=y_test.index
        ).map({
            0: "clean",
            1: "spoofing"
        }).values
    })

    prediction_df["minute"] = prediction_df["time"].dt.floor("min")

    prediction_df["actual_clean"] = (
        prediction_df["actual_label"] == "clean"
    ).astype(int)

    prediction_df["actual_spoofing"] = (
        prediction_df["actual_label"] == "spoofing"
    ).astype(int)

    prediction_df["false_alarm"] = (
        (prediction_df["actual_label"] == "clean") &
        (prediction_df["predicted_label"] == "spoofing")
    ).astype(int)

    prediction_df["missed_attack"] = (
        (prediction_df["actual_label"] == "spoofing") &
        (prediction_df["predicted_label"] == "clean")
    ).astype(int)

    prediction_df["is_error"] = (
        prediction_df["actual_label"] !=
        prediction_df["predicted_label"]
    ).astype(int)

    minute_results = prediction_df.groupby("minute").agg(
        total_records=("record_index", "count"),
        clean_records=("actual_clean", "sum"),
        spoofing_records=("actual_spoofing", "sum"),
        false_alarms=("false_alarm", "sum"),
        missed_attacks=("missed_attack", "sum"),
        total_errors=("is_error", "sum")
    ).reset_index()

    minute_results["error_rate"] = (
        minute_results["total_errors"] /
        minute_results["total_records"]
    )

    minute_results["false_alarm_rate"] = (
        minute_results["false_alarms"] /
        minute_results["clean_records"].replace(0, np.nan)
    )

    minute_results["missed_attack_rate"] = (
        minute_results["missed_attacks"] /
        minute_results["spoofing_records"].replace(0, np.nan)
    )

    file_name = name.lower().replace(" ", "_")

    prediction_df.to_csv(
        REPORT_DIR / f"{file_name}_test_tahminleri.csv",
        index=False,
        encoding="utf-8-sig"
    )

    minute_results.to_csv(
        REPORT_DIR / f"{file_name}_dakikalik_analiz.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDakikalık hata analizi:")
    print(minute_results.to_string(index=False))


    # --------------------------------------------------
    # MODEL HATALARINI KAYDET
    # --------------------------------------------------

    predictions_series = pd.Series(
        predictions,
        index=y_test.index
    )

    # Yanlış sınıflandırılan kayıtların indeksleri
    error_indices = y_test.index[
        (y_test != predictions_series).to_numpy()
    ]

    actual_errors = y_test.loc[error_indices]
    predicted_errors = predictions_series.loc[error_indices]

    # Hata türlerini belirle
    error_types = [
        "Yanlış alarm" if actual == 0 and predicted == 1
        else "Kaçırılan saldırı"
        for actual, predicted in zip(
            actual_errors,
            predicted_errors
        )
    ]

    # Hata tablosunu oluştur
    error_df = pd.DataFrame({
        "record_index": error_indices,
        "time": df.loc[error_indices, "time"].values,
        "actual_label": actual_errors.map({
            0: "clean",
            1: "spoofing"
        }).values,
        "predicted_label": predicted_errors.map({
            0: "clean",
            1: "spoofing"
        }).values,
        "error_type": error_types
    })

    # Model adına göre dosya oluştur
    file_name = name.lower().replace(" ", "_")

    error_file = REPORT_DIR / f"{file_name}_hatalar.csv"
    error_df.to_csv(
        error_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nYanlış sınıflandırılan kayıt sayısı:", len(error_df))
    if error_df.empty:
        print("Test kümesinde yanlış sınıflandırılan kayıt yok.")
    else:
        print(error_df["error_type"].value_counts())

    print("Hata dosyası:", error_file)

    # --------------------------------------------------
    # PERFORMANS METRİKLERİ
    # --------------------------------------------------

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    })

    print("\nAccuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-Score:", round(f1, 4))

    print("\nSınıflandırma raporu:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Clean", "Spoofing"],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ))


# --------------------------------------------------
# 8. SONUÇLARI KAYDET
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORT_DIR / "baseline_sonuclari.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 50)
print("MODEL KARŞILAŞTIRMA SONUÇLARI")
print(results_df.to_string(index=False))

print("\nSonuçlar kaydedildi:")
print(REPORT_DIR / "baseline_sonuclari.csv")


# --------------------------------------------------
# 9. RANDOM FOREST ÖZELLİK ÖNEMİ
# --------------------------------------------------

rf_model = models["Random Forest"]

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.named_steps["model"].feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nEN ÖNEMLİ 15 ÖZELLİK:")
print(feature_importance.head(15).to_string(index=False))

feature_importance.to_csv(
    REPORT_DIR / "ozellik_onemleri.csv",
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 10. SINIFLARA GÖRE ÖZELLİK ORTALAMALARI
# --------------------------------------------------

important_features = [
    "NAV_PVT_tAcc",
    "NAV_CLOCK_fAcc",
    "NAV_POSECEF_ecefY",
    "NAV_DOP_nDOP",
    "NAV_CLOCK_clkB",
    "NAV_POSECEF_ecefZ",
    "NAV_PVT_hMSL",
    "NAV_PVT_vAcc",
    "NAV_PVT_height",
    "NAV_POSECEF_pAcc"
]

# Veri setinde bulunmayan sütunları güvenli biçimde çıkar
important_features = [
    feature for feature in important_features
    if feature in df.columns
]

print("\nSINIFLARA GÖRE ÖZELLİK ORTALAMALARI:")

class_means = df.groupby("label")[important_features].mean().T

print(class_means.to_string())

class_means.to_csv(
    REPORT_DIR / "siniflara_gore_ozellik_ortalamalari.csv",
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 11. SINIFLARA GÖRE İSTATİSTİKSEL DAĞILIM
# --------------------------------------------------

statistics = df.groupby("label")[important_features].agg(
    ["mean", "median", "std", "min", "max"]
)

print("\nSINIFLARA GÖRE İSTATİSTİKSEL DAĞILIM:")
print(statistics.to_string())

statistics.to_csv(
    REPORT_DIR / "siniflara_gore_istatistikler.csv",
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 12. ÖZELLİK DAĞILIM GRAFİKLERİ
# --------------------------------------------------

plot_features = [
    "NAV_PVT_tAcc",
    "NAV_CLOCK_fAcc",
    "NAV_CLOCK_clkB",
    "NAV_DOP_nDOP"
]

for feature in plot_features:

    if feature not in df.columns:
        print(f"Grafik oluşturulamadı; sütun bulunamadı: {feature}")
        continue

    plt.figure(figsize=(9, 5))

    plt.hist(
        df[df["label"] == "clean"][feature].dropna(),
        bins=40,
        alpha=0.6,
        label="Clean",
        density=True
    )

    plt.hist(
        df[df["label"] == "spoofing"][feature].dropna(),
        bins=40,
        alpha=0.6,
        label="Spoofing",
        density=True
    )

    plt.title(f"{feature} - Sınıflara Göre Dağılım")
    plt.xlabel(feature)
    plt.ylabel("Yoğunluk")
    plt.legend()
    plt.grid(alpha=0.2)

    plt.savefig(
        REPORT_DIR / f"{feature}_dagilim.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# --------------------------------------------------
# 13. ÖZELLİK DAĞILIMLARININ SAYISAL ÖRTÜŞMESİ
# --------------------------------------------------

kontrol_edilecek = [
    "NAV_PVT_tAcc",
    "NAV_CLOCK_fAcc",
    "NAV_CLOCK_clkB",
    "NAV_DOP_nDOP"
]

sonuclar = []

for ozellik in kontrol_edilecek:

    if ozellik not in df.columns:
        continue

    temiz = df.loc[
        df["label"] == "clean", ozellik
    ].dropna().to_numpy()

    saldiri = df.loc[
        df["label"] == "spoofing", ozellik
    ].dropna().to_numpy()

    if len(temiz) == 0 or len(saldiri) == 0:
        continue

    alt = min(temiz.min(), saldiri.min())
    ust = max(temiz.max(), saldiri.max())

    if alt == ust:
        ortusme = 1.0
    else:
        hist_temiz, kenarlar = np.histogram(
            temiz,
            bins=40,
            range=(alt, ust),
            density=True
        )

        hist_saldiri, _ = np.histogram(
            saldiri,
            bins=40,
            range=(alt, ust),
            density=True
        )

        bin_genisligi = kenarlar[1] - kenarlar[0]
        ortusme = (
            np.minimum(hist_temiz, hist_saldiri).sum()
            * bin_genisligi
        )

    sonuclar.append({
        "ozellik": ozellik,
        "ortusme_orani": round(float(ortusme), 4),
        "temiz_medyan": round(float(np.median(temiz)), 4),
        "saldiri_medyan": round(float(np.median(saldiri)), 4)
    })

sonuc_df = pd.DataFrame(sonuclar)

print("\n=== DAĞILIM ÖRTÜŞMESİ ===")
print(sonuc_df.to_string(index=False))

sonuc_df.to_csv(
    REPORT_DIR / "dagilim_ortusmeleri.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nDağılım örtüşmesi kaydedildi:")
print(REPORT_DIR / "dagilim_ortusmeleri.csv")

print("\nTemel deneyler ve analiz çıktıları tamamlandı.")
