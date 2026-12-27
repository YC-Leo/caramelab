"""Reference flow charts of Affogato and Crepe, written by hand from reading their code.

They are what an engineer reading the code would draw: the steps that run for a configuration, the steps that must
not appear as run, the data connections between steps, and the settings that differ from the defaults. A drawing
made in review mode is checked against them for missing steps, invented steps and missing connections.

Each step names the code that carries it out (function, method or class short names; any one present counts). Steps
are conditional on the scenario: a step listed under `absent` exists in the code but does not run for that
configuration, and showing it as run would mislead a reader.

Targets per scenario, in review mode (``record(user_packages='caramelab', review=True)``):

- every `present` step shown as run, and no `absent` step shown as run;
- at least 80% of `edges` drawn (directly or through folded helpers);
- every setting in `changed` listed as changed on the model's machine;
- at most 25 machines at detail level 2;
- forecasts exactly equal with and without recording.

Code facts the drawing must not contradict (not scorable automatically, checked by eye on the pages):

- Affogato: the daily total (ridge regression per lead day, `_fit_ridge`) and the hourly shape (`analogue_shapes`)
  are multiplied in `DailyShapeRegressor._entity_hourly`; `ResidualBiasCorrector` adds the recent error at the same
  lead; `LeadSwitchForecaster` sends leads below `switch_lead` to that corrected regression and the others to
  `EWMAProfile` (default `switch_lead=8`: never); `ResidualQuantileForecaster` adds the day-part ranges on every
  predict; the fallback model is fitted and predicted on every run and replaces only days the engine cannot forecast.
- Crepe: there is no fitted engine; predict builds a `SeriesReplay` and, for each lead day, retrieves candidate days
  (`candidates`), ranks them (`distances`, `gate`, calendar penalty) and averages their continuations
  (`analogue_step`); `gate` runs with every gate switched off by default (no effect); the level shift
  (`reconstruction`) and the fallback are inline code, visible only through settings and status.
"""
import numpy as np
import pandas as pd

from caramelab.affogato import Affogato
from caramelab.crepe import Crepe

HOUR = np.arange(24)
SHAPE = 1 + 0.6 * np.exp(-((HOUR - 8) / 2.0) ** 2) + np.exp(-((HOUR - 18) / 2.5) ** 2)


def series(days=420, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.date_range('2023-01-02', periods=days, freq='D')
    level = 100 + 15 * (np.asarray(d.dayofweek) >= 5) + 10 * np.sin(2 * np.pi * np.arange(days) / 365.25) \
        + rng.normal(0, 4, days)
    Y = rng.poisson(level[:, None] * SHAPE[None] / SHAPE.sum() * 24).astype(float)
    return pd.Series(Y.ravel(), index=pd.date_range(d[0], periods=days * 24, freq='h'))


def inputs(y, seed=1):
    rng = np.random.default_rng(seed)
    obs = pd.DataFrame({'temp': 15 + rng.normal(0, 3, len(y))}, index=y.index)
    fc = []
    for L in range(1, 8):
        f = pd.DataFrame({'temp': obs.temp.to_numpy() + rng.normal(0, 0.4 * L, len(obs)), 'timestamp': y.index})
        f['issued_at'] = y.index.normalize() - pd.Timedelta(days=L)
        fc.append(f)
    return obs, pd.concat(fc, ignore_index=True)


Y = series()
WEATHER, WEATHER_FC = inputs(Y)


def _run(Model, params=None, fit=None, horizon=72, predict=None):
    def run():
        model = Model(**(params or {})).fit(Y, **(fit or {}))
        return model.predict(horizon, **(predict or {}))
    return run


EXOG = dict(exog=WEATHER, exog_forecasts=WEATHER_FC, exog_variables=['temp'])

# ------------------------------------------------------------------ Affogato
A_ALWAYS = {
    'check input': ('as_series',),
    'stack into days': ('to_days',),
    'hourly shape from similar days': ('analogue_shapes',),
    'daily total regression': ('_fit_ridge', 'DailyShapeRegressor'),
    'recent-error correction': ('ResidualBiasCorrector', 'ew_residual_mean'),
    'day-part ranges': ('ResidualQuantileForecaster', '_entity_quantiles'),
    'fallback model': ('PersistenceEnsemble',),
    'hourly table': ('slot_times', '_long'),
}
A_EDGES = [('Y', 'check input'), ('check input', 'stack into days'), ('stack into days', 'daily total regression'),
           ('stack into days', 'fallback model'), ('daily total regression', 'hourly table')]
A_OPTIONAL = {
    'smoothed profile (days from switch_lead)': ('EWMAProfile',),
    'annual memory': ('blend', 'cached_proposals'),
    'annual memory established': ('establish',),
    'external inputs': ('ExogTable',),
    'resolution inferred': ('infer_resolution',),
    'whole-unit forecasts': ('quantize_days',),
}


def _a(present=(), changed=(), edges=()):
    absent = {k: v for k, v in A_OPTIONAL.items() if k not in present}
    return dict(present={**A_ALWAYS, **{k: A_OPTIONAL[k] for k in present}}, absent=absent,
                edges=A_EDGES + list(edges), changed=list(changed))


# ------------------------------------------------------------------ Crepe
C_ALWAYS = {
    'check input': ('as_series',),
    'stack into days': ('to_days',),
    'context features': ('make_features', 'fit_features'),
    'complete contexts': ('complete_context',),
    'candidate days': ('candidates',),
    'match distances': ('distances',),
    'gate (all switches off)': ('gate',),
    'average continuations': ('analogue_step',),
    'peak hour': ('peak_step', 'decide'),
    'hourly table': ('slot_times', '_forecast_from_raw'),
}
C_EDGES = [('Y', 'check input'), ('check input', 'stack into days'), ('context features', 'match distances'),
           ('candidate days', 'match distances'), ('match distances', 'average continuations'),
           ('average continuations', 'hourly table')]
C_OPTIONAL = {
    'annual members': ('annual_members', '_annual_combine'),
    'annual memory established': ('establish',),
    'external retrieval term': ('RetrievalTerm',),
    'external level correction': ('Correction',),
    'scenario range at a coverage': ('weighted_scenario_bounds',),
    'resolution inferred': ('infer_resolution',),
    'whole-unit forecasts': ('quantize_days',),
}


def _c(present=(), changed=(), edges=()):
    absent = {k: v for k, v in C_OPTIONAL.items() if k not in present}
    return dict(present={**C_ALWAYS, **{k: C_OPTIONAL[k] for k in present}}, absent=absent,
                edges=C_EDGES + list(edges), changed=list(changed))


FORCE_A = dict(annual_memory='force', annual_magnitude_weight=.3, annual_shape_weight=.3)
FORCE_C = dict(annual_memory='force', annual_weight=.3)

SCENARIOS = {
    'affogato_default': (_run(Affogato), 'Affogato', _a()),
    'affogato_smooth_profile': (_run(Affogato, dict(preset='smooth_profile')), 'Affogato',
                                _a(['smoothed profile (days from switch_lead)'],
                                   ['preset', 'use_season', 'shape_ewma_weight', 'resid_halflife', 'switch_lead'])),
    'affogato_annual': (_run(Affogato, FORCE_A), 'Affogato',
                        _a(['annual memory'], ['annual_memory', 'annual_magnitude_weight', 'annual_shape_weight'])),
    'affogato_exog': (_run(Affogato, fit=EXOG), 'Affogato',
                      _a(['external inputs'], edges=[('WEATHER', 'external inputs')])),
    'affogato_resolution': (_run(Affogato, dict(target_resolution='auto')), 'Affogato',
                            _a(['resolution inferred', 'whole-unit forecasts'], ['target_resolution'])),
    'crepe_default': (_run(Crepe, horizon=48), 'Crepe', _c()),
    'crepe_annual': (_run(Crepe, FORCE_C, horizon=48), 'Crepe',
                     _c(['annual members'], ['annual_memory', 'annual_weight'])),
    'crepe_exog': (_run(Crepe, fit=EXOG, horizon=48), 'Crepe',
                   _c(['external retrieval term', 'external level correction'],
                      edges=[('WEATHER', 'external retrieval term')])),
    'crepe_scenarios': (_run(Crepe, horizon=48, predict=dict(scenarios=True, scenario_coverage=0.8)), 'Crepe',
                        _c(['scenario range at a coverage'])),
    'crepe_resolution': (_run(Crepe, dict(target_resolution='auto'), horizon=48), 'Crepe',
                         _c(['resolution inferred', 'whole-unit forecasts'], ['target_resolution'])),
}
