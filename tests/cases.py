"""Synthetic test cases with external inputs (software behaviour only)."""
import numpy as np
import pandas as pd

HOUR = np.arange(24)
SHAPE = 1 + 0.6 * np.exp(-((HOUR - 8) / 2.0) ** 2) + np.exp(-((HOUR - 18) / 2.5) ** 2)


def weather_case(model, days=None, seed=0, start='2023-01-02', tz=None, max_lead=None):
    """Hourly target driven by a daily 'temp' (rising below 15 and above 22) plus an unrelated 'noise' input.
    Issued forecasts = observed + error growing with lead. The two models' tests use slightly different
    cases: 'affogato' (500 days, issued 1..7 days ahead, weak hourly wave) and 'crepe' (480 days,
    issued 1..3 days ahead, stronger hourly wave)."""
    days = days or (500 if model == 'affogato' else 480)
    max_lead = max_lead or (7 if model == 'affogato' else 3)
    rng = np.random.default_rng(seed)
    d = pd.date_range(start, periods=days, freq='D')
    doy = np.asarray(d.day_of_year)
    temp = 15 + 10 * np.sin(2 * np.pi * (doy - 110) / 365.25) + rng.normal(0, 3, days)
    noise = rng.normal(0, 1, days)
    level = 100 + 6 * np.maximum(0, 15 - temp) + 8 * np.maximum(0, temp - 22)
    Y = rng.poisson(level[:, None] * SHAPE[None] / SHAPE.sum() * 24).astype(float)
    idx = pd.date_range(start, periods=days * 24, freq='h', tz=tz)
    y = pd.Series(Y.ravel(), index=idx)
    if model == 'affogato':
        hourly = lambda v: np.repeat(v, 24) + 0.5 * np.tile(np.sin(2 * np.pi * (HOUR - 9) / 24), days) * (v.std() > 0.5)
        obs = pd.DataFrame({'temp': hourly(temp), 'noise': hourly(noise)}, index=idx)
    else:
        wave = np.tile(np.sin(2 * np.pi * (HOUR - 9) / 24), days)
        obs = pd.DataFrame({'temp': np.repeat(temp, 24) + 3 * wave, 'noise': np.repeat(noise, 24) + 0.3 * wave}, index=idx)
    fc = []
    for L in range(1, max_lead + 1):
        f = pd.DataFrame({'temp': obs.temp.to_numpy() + rng.normal(0, 0.4 * L, len(obs)),
                          'noise': obs.noise.to_numpy() + rng.normal(0, 0.4 * L, len(obs))})
        f['timestamp'] = idx
        f['issued_at'] = idx.normalize() - pd.Timedelta(days=L)
        fc.append(f)
    return y, obs, pd.concat(fc, ignore_index=True)


def cut(y, obs, fc, issue):
    """Inputs as known at the end of `issue` (a local date)."""
    end = pd.Timestamp(issue) + pd.Timedelta(days=1)
    wall = lambda i: i.tz_localize(None) if getattr(i, 'tz', None) is not None else i
    iss = pd.DatetimeIndex(fc.issued_at)
    return (y[wall(y.index) < end], obs[wall(obs.index) < end],
            fc[np.asarray(wall(iss) <= pd.Timestamp(issue))].copy())
