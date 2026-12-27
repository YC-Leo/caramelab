"""A small custom algorithm for the blueprint tests: plain functions and classes, no framework.

Everything here counts its own calls in TOUCHED, so a test can check that making a blueprint ran none of it.
"""
import numpy as np
from sklearn.linear_model import Ridge

TOUCHED = []


def clean(X):
    """Replace missing values with zeros."""
    TOUCHED.append('clean')
    return np.nan_to_num(X)


def clip(Z, lo=-5.0, hi=5.0):
    TOUCHED.append('clip')
    return np.clip(Z, lo, hi)


class Scaler:
    """Centre each column on its training mean."""

    def fit(self, X, y=None):
        """Learn the column means."""
        TOUCHED.append('Scaler.fit')
        self.mean_ = X.mean(axis=0)
        return self

    def transform(self, X):
        """Subtract the learned means."""
        TOUCHED.append('Scaler.transform')
        return X - self.mean_


class Notes(list):
    """A list subclass whose protocol methods must never run during inspection."""

    def __len__(self):
        TOUCHED.append('Notes.__len__')
        return super().__len__()

    def __iter__(self):
        TOUCHED.append('Notes.__iter__')
        return super().__iter__()


class Shapey:
    """Looks like data through properties; reading them would run user code."""

    @property
    def shape(self):
        TOUCHED.append('Shapey.shape')
        return (3,)

    @property
    def dtype(self):
        TOUCHED.append('Shapey.dtype')
        return 'float64'

    def __getattr__(self, name):
        TOUCHED.append(f'Shapey.__getattr__({name})')
        raise AttributeError(name)


class StackModel:
    """Clean, scale, then a ridge regression; optionally clip the predictions."""

    def __init__(self, alpha=1.0, clip_output=True, notes=None, payload=None):
        self.alpha = alpha
        self.clip_output = clip_output
        self.notes = notes if notes is not None else Notes(['v1'])
        self.payload = payload if payload is not None else Shapey()
        self.scaler = Scaler()
        self.model = Ridge(alpha=alpha)

    def fit(self, X, y):
        """Learn the scaling and the regression."""
        TOUCHED.append('StackModel.fit')
        Z = self._features(X, fit=True)
        self.model.fit(Z, y)
        return self

    def predict(self, X):
        """Predict from new rows."""
        TOUCHED.append('StackModel.predict')
        Z = self._features(X)
        out = self.model.predict(Z)
        if self.clip_output:
            out = clip(out)
        return out

    def score(self, X, y):
        TOUCHED.append('StackModel.score')
        return -float(((self.predict(X) - y) ** 2).mean())

    def explain(self, name):
        """Run a helper chosen by name (cannot be resolved without running the code)."""
        TOUCHED.append('StackModel.explain')
        return getattr(self, name)()

    def _features(self, X, fit=False):
        C = clean(X)
        if fit:
            self.scaler.fit(C)
        return self.scaler.transform(C)
