FILE: TemporalResidual_Hybrid\lightgbm_head.py
TOTAL LINES: 116

   2: import numpy as np
   3: from lightgbm import LGBMClassifier
   6: class LightGBMHead:
  14:         self.model = LGBMClassifier(
  23:             class_weight="balanced",
  43:         self.model.fit(
  57:         return self.model.predict(X)
  66:         return self.model.predict_proba(X)
  68:     def get_feature_importance(self):
  70:         return self.model.feature_importances_
  74: # MODÃœL TESTÄ°
  77: if __name__ == "__main__":
  91:     classifier = LightGBMHead()
  93:     classifier.fit(
  98:     predictions = classifier.predict(
 102:     probabilities = classifier.predict_proba(
 106:     print("EÄŸitim testi baÅŸarÄ±lÄ±.")
 110:         classifier.get_feature_importance()
 116:     print("LightGBM modÃ¼lÃ¼ baÅŸarÄ±yla test edildi.")
