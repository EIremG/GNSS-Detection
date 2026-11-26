FILE: 00_Common\preprocessing.py
TOTAL LINES: 28

   1: from sklearn.impute import SimpleImputer
   2: from sklearn.preprocessing import StandardScaler
   5: def preprocess_fold(X_train, X_test):
   8:     Test verisine eğitimden öğrenilen dönüşümleri uygular.
  14:     X_test_imputed = imputer.transform(X_test)
  19:     X_test_scaled = scaler.transform(X_test_imputed)
  23:         "X_test_tree": X_test_imputed,
  25:         "X_test_scaled": X_test_scaled,
