"""Runs of Affogato and Crepe on synthetic series (software behaviour only), used by the experimental recording
tests."""
import numpy as np
import pandas as pd

from caramelab.affogato import Affogato
from caramelab.crepe import Crepe

HOUR = np.arange(24)
SHAPE = 1 + 0.6 * np.exp(-((HOUR - 8) / 2.0) ** 2) + np.exp(-((HOUR - 18) / 2.5) ** 2)


def make_series(days=200, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.date_range('2023-01-02', periods=days, freq='D')
    level = 100 + 15 * (d.dayofweek >= 5) + rng.normal(0, 4, days)
    Y = rng.poisson(np.asarray(level)[:, None] * SHAPE[None] / SHAPE.sum() * 24).astype(float)
    return pd.Series(Y.ravel(), index=pd.date_range(d[0], periods=days * 24, freq='h'))


def make_inputs(y, seed=1):
    """Hourly 'temp' observations and its forecasts issued 1-3 days ahead."""
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'temp': 15 + rng.normal(0, 3, len(y))}, index=y.index)
    fc = []
    for L in (1, 2, 3):
        f = pd.DataFrame({'temp': obs.temp.to_numpy() + rng.normal(0, 0.4 * L, len(obs)), 'timestamp': y.index})
        f['issued_at'] = y.index.normalize() - pd.Timedelta(days=L)
        fc.append(f)
    return obs, pd.concat(fc, ignore_index=True)


# ------------------------------------------------------------------ user scripts
def run_affogato_week():
    y = make_series()
    model = Affogato().fit(y)
    return model.predict(168)


def run_crepe_scenarios():
    y = make_series()
    model = Crepe().fit(y)
    return model.predict(48, scenarios=True)


def run_affogato_inputs():
    y = make_series()
    weather, weather_fc = make_inputs(y)
    model = Affogato().fit(y, exog=weather, exog_forecasts=weather_fc, exog_variables=['temp'])
    return model.predict(72)


def split_last_week(series):
    return series.iloc[:-168], series.iloc[-168:]


def blend(a, b):
    return (a + b) / 2


def mae(actual, forecast):
    return float(np.mean(np.abs(actual - forecast)))


def run_backtest_blend():
    y = make_series()
    train, test = split_last_week(y)
    fa = Affogato().fit(train).predict(168).forecast.to_numpy()
    fc = Crepe().fit(train).predict(168).forecast.to_numpy()
    avg = blend(fa, fc)
    return mae(test.to_numpy(), avg)


RUNS = {
    'affogato_week': (run_affogato_week, 'record', {'y': 'input', 'Affogato': 'model'}),
    'crepe_scenarios': (run_crepe_scenarios, 'record', {'y': 'input', 'Crepe': 'model'}),
    'affogato_inputs': (run_affogato_inputs, 'record',
                        {'y': 'input', 'weather': 'input', 'weather_fc': 'input', 'Affogato': 'model'}),
    'backtest_blend': (run_backtest_blend, 'record',
                       {'y': 'input', 'split_last_week': 'split', 'Affogato': 'model', 'Crepe': 'model',
                        'blend': 'combine', 'mae': 'metric'}),
}

# blueprint() of a fitted Affogato: its engine parts, as a reader of the model guide would name them.
BLUEPRINT_AFFOGATO = {
    'Affogato': 'model', 'DailyShapeRegressor': 'model', 'EWMAProfile': 'model', 'PersistenceEnsemble': 'model',
    'ResidualBiasCorrector': 'calibrate', 'ResidualQuantileForecaster': 'calibrate', 'LeadSwitchForecaster': 'route',
}
