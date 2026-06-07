import numpy as np
from sklearn.linear_model import LogisticRegression

class PlattCalibratedXGB:
    def __init__(self, base_model):
        self.base   = base_model
        self.platt  = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        self.fitted = False

    def fit_calibration(self, X_cal, y_cal):
        raw_prob = self.base.predict_proba(X_cal)[:, 1].reshape(-1, 1)
        self.platt.fit(raw_prob, y_cal)
        self.fitted = True

    def predict_proba(self, X):
        raw_prob = self.base.predict_proba(X)[:, 1].reshape(-1, 1)
        if self.fitted:
            return self.platt.predict_proba(raw_prob)
        return self.base.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def feature_importances_(self):
        return self.base.feature_importances_
