"""Shared fixtures. Tests that take the ``K`` fixture run once per model; all other tests run once.

``K`` describes one model: its module, class and configuration class, the horizon its tests forecast (Affogato
168 h, Crepe 48 h), the arguments that switch its annual memory on, and its interval method. Synthetic series test
software behaviour only; forecasting accuracy is measured on real data elsewhere.
"""
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest

import caramelab.affogato
import caramelab.crepe

DATA = Path(__file__).parent / 'data'


@dataclass(frozen=True)
class Spec:
    name: str
    M: ModuleType                  # caramelab.affogato or caramelab.crepe
    Model: type
    Config: type
    H: int                         # horizon used by the shared tests
    H_short: int                   # a horizon shorter than 7 days
    annual_force: dict             # constructor arguments of a forced annual memory
    intervals: str                 # the model's interval-type method

    @property
    def summary(self):
        return self.M.summary

    @property
    def profile(self):
        return self.M.profile

    def __repr__(self):
        return self.name


SPECS = {
    'affogato': Spec('affogato', caramelab.affogato, caramelab.affogato.Affogato, caramelab.affogato.AffogatoConfig,
                     168, 72, dict(annual_memory='force', annual_magnitude_weight=.3, annual_shape_weight=.3),
                     'predict_quantiles'),
    'crepe': Spec('crepe', caramelab.crepe, caramelab.crepe.Crepe, caramelab.crepe.CrepeConfig,
                  48, 48, dict(annual_memory='force', annual_weight=.3), 'predict_scenarios'),
}


@pytest.fixture(params=list(SPECS), scope='module')
def K(request):
    return SPECS[request.param]


def to_series(Y, start='2023-01-02', tz=None):
    idx = pd.date_range(start, periods=Y.size, freq='h', tz=tz)
    return pd.Series(np.asarray(Y, float).ravel(), index=idx)


def make_series(days=400, seed=0, start='2023-01-02', tz=None, scale=1.0):
    rng = np.random.default_rng(seed)
    d = pd.date_range(start, periods=days, freq='D')
    hour = np.arange(24)
    base = 20 + 15 * np.exp(-((hour - 8) / 2.0) ** 2) + 25 * np.exp(-((hour - 18) / 2.5) ** 2)
    wk = np.where(np.asarray(d.day_of_week) >= 5, 0.6, 1.0)
    Y = rng.poisson(base[None, :] * wk[:, None]).astype(float) * scale
    return to_series(Y, start, tz)


def reference(model):
    with np.load(DATA / f'{model}_reference.npz') as z:
        return {k: z[k] for k in z.files}


@pytest.fixture
def series():
    return make_series()
