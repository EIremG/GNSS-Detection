import numpy as np
from lightgbm import LGBMClassifier


class LightGBMHead:

    def __init__(self, random_state=42):

        self.model = LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=300,
            learning_rate=0.03,
            max_depth=-1,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=random_state,
            n_jobs=-1,
            verbosity=-1
        )

    def fit(self, X_train, y_train):

        X_train = np.asarray(X_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=int)

        if set(np.unique(y_train)) != {0, 1, 2}:
            raise ValueError("Eğitim verisinde üç sınıf da bulunmalıdır.")

        self.model.fit(X_train, y_train)
        return self

    def predict(self, X):

        X = np.asarray(X, dtype=np.float32)
        return self.model.predict(X).astype(int)

    def predict_proba(self, X):

        X = np.asarray(X, dtype=np.float32)
        return self.model.predict_proba(X)

    def get_feature_importance(self):
        return self.model.feature_importances_


if __name__ == "__main__":

    print("LightGBM üç sınıf testi...")

    rng = np.random.default_rng(42)

    X_dummy = rng.normal(size=(300, 32)).astype(np.float32)
    y_dummy = np.array([0, 1, 2] * 100)

    classifier = LightGBMHead()
    classifier.fit(X_dummy, y_dummy)

    predictions = classifier.predict(X_dummy[:10])
    probabilities = classifier.predict_proba(X_dummy[:10])

    print("Tahmin boyutu:", predictions.shape)
    print("Olasılık boyutu:", probabilities.shape)
    print("Özellik önem sayısı:", len(classifier.get_feature_importance()))

    assert predictions.shape == (10,)
    assert probabilities.shape == (10, 3)

    print("LightGBM üç sınıf testi başarılı.")
