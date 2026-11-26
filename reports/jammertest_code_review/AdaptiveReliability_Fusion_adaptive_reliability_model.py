FILE: AdaptiveReliability_Fusion\adaptive_reliability_model.py
TOTAL LINES: 95

   1: import numpy as np
   3: from sklearn.ensemble import RandomForestClassifier
   4: from sklearn.svm import SVC
   6: from sklearn.metrics import balanced_accuracy_score
  10: # 1. RANDOM FOREST MODELÄ°
  13: def create_random_forest():
  15:     return RandomForestClassifier(
  17:         class_weight="balanced",
  24: # 2. SVM MODELÄ°
  27: def create_svm():
  33:         class_weight="balanced",
  40: # 3. MODEL GÃœVENÄ°LÄ°RLÄ°K HESAPLAMA
  43: def calculate_reliability_weights(
  46:     svm_probabilities
  53:     svm_predictions = (
  54:         svm_probabilities >= 0.5
  62:     svm_reliability = balanced_accuracy_score(
  64:         svm_predictions
  67:     total = rf_reliability + svm_reliability
  73:     svm_weight = svm_reliability / total
  75:     return rf_weight, svm_weight
  82: def reliability_fusion(
  84:     svm_probabilities,
  86:     svm_weight
  92:         svm_weight * svm_probabilities
