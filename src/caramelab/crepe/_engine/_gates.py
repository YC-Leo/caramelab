"""Memory gate.

The gate is a multiplier in (0, 1] on each candidate; the ranking score is (0.01 + distance) / gate,
so a small gate pushes a candidate down the ranking and lowers its weight.
Components can be switched off individually. The gate is not exposed in the public API in 0.1.0 (off in every preset).
"""
import numpy as np


def gate(age, rel, drift, *, use_age=True, age_halflife=180., use_season=True, season_bandwidth=60.,
         use_reliability=True, reliability_lambda=1., use_drift=True):
    g = np.ones_like(age, dtype=float)
    if use_age:
        g *= np.exp2(-age / age_halflife)
    if use_season:
        cyc = np.abs((age + 182.625) % 365.25 - 182.625)        # days from the same time of year
        g *= .25 + .75 * np.exp(-.5 * (cyc / season_bandwidth) ** 2)
    if use_reliability:
        g *= np.exp(-reliability_lambda * np.maximum(rel - .5, 0))
    if use_drift:
        g *= np.exp2(-age / (age_halflife / (.25 + min(drift, 3.))))
    return np.clip(g, 1e-12, 1)
