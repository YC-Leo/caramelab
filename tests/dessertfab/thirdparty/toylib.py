"""A tiny boosting library that dessertfab knows nothing about."""
import numpy as np


class Stage:
    def __init__(self, shrink=0.5):
        self.shrink = shrink

    def fit(self, X, r):
        self.coef_ = np.linalg.lstsq(X, r, rcond=None)[0] * self.shrink
        return self

    def predict(self, X):
        return X @ self.coef_


class ToyBoost:
    def __init__(self, n_stages=3):
        self.n_stages = n_stages

    def fit(self, X, y):
        self.stages, r = [], y.astype(float)
        for _ in range(self.n_stages):
            s = Stage().fit(X, r)
            r = r - s.predict(X)
            self.stages.append(s)
        return self

    def predict(self, X):
        return sum(s.predict(X) for s in self.stages)
