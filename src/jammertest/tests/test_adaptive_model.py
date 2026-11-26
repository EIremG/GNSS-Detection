import numpy as np

from adaptive_reliability_model import (
    create_random_forest,
    create_svm,
    calculate_reliability_weights,
    reliability_fusion
)


# Örnek test verileri
y_true = np.array([0, 0, 1, 1, 0, 1])

rf_probabilities = np.array([
    0.10, 0.20, 0.90, 0.80, 0.30, 0.85
])

svm_probabilities = np.array([
    0.15, 0.25, 0.75, 0.85, 0.40, 0.70
])


# Modelleri oluştur
rf_model = create_random_forest()
svm_model = create_svm()


# Güvenilirlik ağırlıklarını hesapla
rf_weight, svm_weight = calculate_reliability_weights(
    y_true,
    rf_probabilities,
    svm_probabilities
)


# Füzyon işlemi
fused_probabilities = reliability_fusion(
    rf_probabilities,
    svm_probabilities,
    rf_weight,
    svm_weight
)


print("Random Forest modeli:", type(rf_model).__name__)
print("SVM modeli:", type(svm_model).__name__)

print("\nRF ağırlığı:", rf_weight)
print("SVM ağırlığı:", svm_weight)

print("\nFüzyon olasılıkları:")
print(fused_probabilities)

print("\nTest başarılı!")