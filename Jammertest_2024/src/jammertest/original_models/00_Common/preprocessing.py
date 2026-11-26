from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


def preprocess_fold(X_train, X_test):
    """
    Ön işlemeyi yalnızca eğitim verisine göre öğrenir.
    Test verisine eğitimden öğrenilen dönüşümleri uygular.
    """

    imputer = SimpleImputer(strategy="median")

    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train_imputed)
    X_test_scaled = scaler.transform(X_test_imputed)

    return {
        "X_train_tree": X_train_imputed,
        "X_test_tree": X_test_imputed,
        "X_train_scaled": X_train_scaled,
        "X_test_scaled": X_test_scaled,
        "imputer": imputer,
        "scaler": scaler
    }
