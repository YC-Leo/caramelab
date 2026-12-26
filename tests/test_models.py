"""The common model contract (run for both models), then behaviour specific to one model."""
import hashlib
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from caramelab.affogato import Affogato
from caramelab.crepe import Crepe
from conftest import make_series, reference, to_series

SHARED_MODULES = ('validation.py', 'exog.py', 'resolution.py', 'summary.py', 'profile.py')
# The input contract (validation.py) is pinned: any change to it must be deliberate and update this hash.
VALIDATION_SHA256 = '97c0fe7453e8906088f4308a375290042f16d72908fcef5029cbae141e258c25'


# ---------------------------------------------------------------- numerical parity with the reference forecasts
@pytest.mark.parametrize('model, preset', [('affogato', 'default'), ('affogato', 'smooth_profile'),
                                           ('crepe', 'default'), ('crepe', 'level_shift')])
@pytest.mark.parametrize('seed', [1, 2])
def test_matches_reference(model, preset, seed):
    ref = reference(model)
    y = to_series(ref[f'series{seed}'])
    m = (Affogato if model == 'affogato' else Crepe)(preset).fit(y)
    h = 168 if model == 'affogato' else 48
    f = m.predict(h)
    assert (f.status == 'ok').all()
    np.testing.assert_allclose(f.forecast.to_numpy().reshape(h // 24, 24), ref[f'{preset}_{seed}'], rtol=1e-6, atol=1e-6)
    if model == 'crepe':
        np.testing.assert_array_equal(m.predict_peak(h).peak_hour.to_numpy(), ref[f'{preset}_{seed}_peak'])


# ---------------------------------------------------------------- API
def test_output_shape_and_columns(K, series):
    f = K.Model().fit(series).predict(K.H_short)
    assert list(f.columns) == ['forecast', 'lead_day', 'issue_date', 'status']
    assert len(f) == K.H_short and f.index.is_monotonic_increasing
    assert f.index[0] == series.index[-1] + pd.Timedelta(hours=1)
    assert sorted(f.lead_day.unique()) == list(range(1, K.H_short // 24 + 1))
    assert (f.forecast >= 0).all()



def test_shared_api(K, series):
    """Both models share defaults, argument order and output columns wherever the concept is the same."""
    import inspect
    m = K.Model().fit(series)
    assert len(m.predict()) == 24                                            # default horizon: one day
    for meth in ('predict', 'predict_peak', 'forecast_diagnostics', 'exog_diagnostics', K.intervals):
        assert inspect.signature(getattr(m, meth)).parameters['horizon'].default == 24
    for meth in ('predict', 'predict_peak', 'forecast_diagnostics', K.intervals):
        assert list(inspect.signature(getattr(m, meth)).parameters)[:3] == ['horizon', 'exog', 'exog_forecasts']
    pk = m.predict_peak(48)
    assert list(pk.columns[:4]) == ['lead_day', 'date', 'peak_time', 'peak_hour'] and pk.columns[-1] == 'status'
    assert pk.peak_hour.between(0, 23).all()
    assert (pk.peak_time.dt.hour == pk.peak_hour).all()                      # no DST day in this series
    d = m.exog_diagnostics()
    assert d.empty and list(d.columns[:7]) == ['stage', 'lead_day', 'variable', 'relevance', 'used', 'effect',
                                                 'train_rows']

PARAMS = {   # (preset, override, preset-implied value, set_params change, invalid settings)
    'affogato': ('smooth_profile', dict(alpha=5.0), ('switch_lead', 3), dict(n_analogues=10),
                 [(dict(alpha=0), 'alpha'), (dict(switch_lead=1), 'switch_lead')]),
    'crepe': ('level_shift', dict(n_analogues=15), ('reconstruction', 'damped'), dict(calendar_match='weekday'),
              [(dict(n_analogues=0), 'n_analogues'), (dict(reconstruction='full'), 'reconstruction')]),
}


def test_params_roundtrip_and_validation(K):
    preset, override, (key, implied), change, invalid = PARAMS[K.name]
    m = K.Model(preset, **override)
    p = m.get_params()
    assert p['preset'] == preset and p[key] == implied and all(p[k] == v for k, v in override.items())
    m.set_params(**change)
    assert all(getattr(m.config, k) == v for k, v in {**change, **override}.items())
    with pytest.raises(ValueError, match='unknown parameter'):
        K.Model(nonsense=1)
    with pytest.raises(ValueError, match='unknown preset'):
        K.Model('no_such_preset')
    for bad, msg in invalid:
        with pytest.raises(ValueError, match=msg):
            K.Model(**bad)
    c = K.Config.from_dict(K.Config.from_preset('default').to_dict())
    assert c == K.Config.from_preset('default')


@pytest.mark.parametrize('h', [0, 12, 25, 60, 192, -24])
def test_bad_horizons(K, series, h):
    m = K.Model().fit(series)
    with pytest.raises(ValueError, match='horizon'):
        m.predict(h)


def test_not_fitted(K):
    with pytest.raises(RuntimeError, match='not fitted'):
        K.Model().predict(24)


def test_predict_does_not_change_state_and_is_deterministic(K, series):
    m = K.Model().fit(series)
    a, b = m.predict(K.H), m.predict(K.H)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(a, K.Model().fit(series).predict(K.H))


def test_save_load_roundtrip(K, series, tmp_path):
    m = K.Model(n_analogues=12).fit(series[:-24 * 30])
    m.update(series[-24 * 30:], refit=False)
    m.save(tmp_path / 'm')
    assert not any(p.suffix == '.pkl' for p in (tmp_path / 'm').iterdir())
    m2 = K.Model.load(tmp_path / 'm')
    pd.testing.assert_frame_equal(m.predict(K.H), m2.predict(K.H))
    assert m2.get_params() == m.get_params()


def test_update_with_refit_equals_fresh_fit(K, series):
    a = K.Model().fit(series[:-24 * 20]).update(series[-24 * 20:], refit=True).predict(K.H)
    pd.testing.assert_frame_equal(a, K.Model().fit(series).predict(K.H))


def test_update_rejects_overlap(K, series):
    m = K.Model().fit(series)
    with pytest.raises(K.M.InputError, match='after the last fitted timestamp'):
        m.update(series[-48:])


def test_array_input_and_dataframe_input(K, series):
    a = K.Model().fit(series.to_numpy(), timestamps=series.index).predict(24)
    pd.testing.assert_frame_equal(a, K.Model().fit(series.to_frame('v')).predict(24))


# ---------------------------------------------------------------- information discipline
def test_partial_trailing_day_is_not_used(K, series):
    """Forecasts are issued from the last complete day: hours of a partly observed next day must not change them."""
    full = K.Model().fit(series).predict(K.H)
    extra = pd.Series(1000.0, index=pd.date_range(series.index[-1] + pd.Timedelta(hours=1), periods=10, freq='h'))
    pd.testing.assert_frame_equal(full, K.Model().fit(pd.concat([series, extra])).predict(K.H))


def test_history_after_issue_never_reaches_forecast(K, series):
    """Changing data that is not given to the model cannot matter; changing the last day must."""
    cut = series[:-24 * 50]
    base = K.Model().fit(cut).predict(48)
    changed = series.copy(); changed[-24 * 50:] *= 3
    assert base.equals(K.Model().fit(changed[:-24 * 50]).predict(48))
    last = cut.copy(); last[-24:] *= 3
    assert not base.forecast.equals(K.Model().fit(last).predict(48).forecast)


# ---------------------------------------------------------------- difficult inputs
def test_insufficient_history_falls_back_or_is_flagged(K):
    f = K.Model().fit(make_series(days=20)).predict(48)
    assert (f.status == 'fallback').all() and f.forecast.notna().all()
    f = K.Model(fallback=False).fit(make_series(days=20)).predict(24)
    assert (f.status == 'insufficient_history').all() and f.forecast.isna().all()


def test_constant_zero_and_intermittent_series(K):
    rng = np.random.default_rng(3)
    for v in (np.full(24 * 200, 5.0), np.zeros(24 * 200), rng.poisson(0.05, 24 * 300).astype(float)):
        f = K.Model().fit(pd.Series(v, index=pd.date_range('2023-01-01', periods=v.size, freq='h'))).predict(K.H_short)
        assert f.forecast.notna().all() and (f.forecast >= 0).all()


def test_missing_hours_and_days(K, series):
    y = series.copy()
    y.iloc[24 * 100 + 3] = np.nan                    # one missing hour -> that day is missing
    y = y.drop(y.index[24 * 200:24 * 203])             # three missing days
    assert K.Model().fit(y).predict(K.H).forecast.notna().all()


def test_unsorted_input_equals_sorted(K, series):
    a = K.Model().fit(series.sample(frac=1, random_state=0)).predict(48)
    pd.testing.assert_frame_equal(a, K.Model().fit(series).predict(48))


@pytest.mark.parametrize('bad, msg', [
    (lambda s: s.where(s.index != s.index[5], -1.0), 'non-negative'),
    (lambda s: s.where(s.index != s.index[5], np.inf), 'infinity'),
    (lambda s: pd.concat([s, s[:2]]), 'duplicate'),
    (lambda s: s.set_axis(s.index + pd.Timedelta(minutes=30)), 'whole hours'),
])
def test_invalid_inputs(K, series, bad, msg):
    with pytest.raises(K.M.InputError, match=msg):
        K.Model().fit(bad(series))


def test_daylight_saving_days(K):
    y = make_series(days=400, start='2024-06-01', tz='America/New_York')
    y = y[~y.index.duplicated()]
    m = K.Model().fit(y[y.index < pd.Timestamp('2025-03-08', tz='America/New_York')])
    f = m.predict(48)                                 # covers 2025-03-08 and 2025-03-09 (spring forward: 23 hours)
    assert len(f) == 47 and str(f.index.tz) == 'America/New_York'


def test_large_and_small_magnitudes(K):
    for s in (1e-4, 1e6):
        f = K.Model().fit(make_series(scale=s)).predict(48)
        assert np.isfinite(f.forecast).all() and (f.forecast >= 0).all()


# ---------------------------------------------------------------- many series
def test_batch_unequal_histories(K):
    a, b = make_series(days=300, seed=1), make_series(days=200, seed=2)
    df = pd.concat([pd.DataFrame({'id': 'a', 'timestamp': a.index, 'value': a.to_numpy()}),
                    pd.DataFrame({'id': 'b', 'timestamp': b.index, 'value': b.to_numpy()})])
    out = K.M.forecast_many(df, horizon=48)
    assert set(out.id) == {'a', 'b'} and len(out) == 96
    np.testing.assert_allclose(out[out.id == 'a'].forecast.to_numpy(), K.Model().fit(a).predict(48).forecast.to_numpy())
    bad = pd.concat([df, pd.DataFrame({'id': ['c'], 'timestamp': [a.index[0]], 'value': [-1.0]})])
    res = K.M.forecast_many(bad, horizon=24, errors='skip')
    assert 'c' in res.attrs['errors'] and set(res.id) == {'a', 'b'}


# ---------------------------------------------------------------- the two models share these modules unchanged
def test_shared_modules_are_identical_and_the_input_contract_is_pinned():
    import caramelab.affogato
    import caramelab.crepe
    a, c = Path(caramelab.affogato.__file__).parent, Path(caramelab.crepe.__file__).parent
    digest = lambda p: hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    for name in SHARED_MODULES:
        assert digest(a / name) == digest(c / name), f'{name} differs between the two models'
    assert digest(a / 'validation.py') == VALIDATION_SHA256


# ---------------------------------------------------------------- Affogato only
def test_affogato_quantiles_and_peak(series):
    m = Affogato().fit(series)
    q = m.predict_quantiles(48)
    assert len(q) == 8 and set(q.part) == {'night', 'morning', 'afternoon', 'evening'}
    ok = q.dropna(subset=['q10', 'q90'])
    assert (ok.q10 <= ok.q50).all() and (ok.q50 <= ok.q90).all()
    pk = m.predict_peak(48)
    assert len(pk) == 2 and pk.peak_value.notna().all()


def test_affogato_holidays_required_when_switched_on(series):
    from caramelab.affogato import InputError
    with pytest.raises(InputError, match='holidays'):
        Affogato(use_holidays=True).fit(series)
    hol = pd.date_range('2023-01-01', '2024-12-31', freq='MS')
    assert (Affogato(use_holidays=True).fit(series, holidays=hol).predict(24).status == 'ok').all()


# ---------------------------------------------------------------- Crepe only
def test_crepe_seven_days_without_warnings_and_the_first_two_days_unchanged(series):
    m = Crepe().fit(series)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        f48 = m.predict(48)
        for h in (72, 168):
            f = m.predict(h)
            assert len(f) == h and list(f.lead_day.unique()) == list(range(1, h // 24 + 1))
            pd.testing.assert_series_equal(f.forecast.iloc[:48], f48.forecast)
        assert len(m.predict_peak(168)) == 7


def test_crepe_scenarios_and_peak(series):
    m = Crepe().fit(series)
    f = m.predict(48, scenarios=True)
    assert {'scenario_low', 'scenario_high'} <= set(f.columns)
    assert (f.scenario_low <= f.forecast + 1e-9).all() and (f.forecast <= f.scenario_high + 1e-9).all()
    pk = m.predict_peak(48)
    assert len(pk) == 2 and pk.peak_hour.between(0, 23).all() and pk.peak_confidence.between(0, 1).all()


def test_crepe_holidays_change_calendar_matching(series):
    hol = pd.date_range('2023-01-01', '2024-12-31', freq='MS')
    a = Crepe().fit(series, holidays=hol).predict(48)
    assert (a.status == 'ok').all()
    nxt = series.index[-1].normalize() + pd.Timedelta(days=1)
    assert not a.forecast.equals(Crepe().fit(series, holidays=[nxt]).predict(48).forecast)


def test_scikit_learn_conventions(K, series):
    """clone, check_is_fitted, NotFittedError and pickling behave as in scikit-learn."""
    import pickle
    from sklearn.base import clone
    from sklearn.exceptions import NotFittedError as SkNotFittedError
    from sklearn.utils.validation import check_is_fitted
    preset, override, _, _, _ = PARAMS[K.name]
    m = K.Model(preset, **override)
    c = clone(m)
    assert c.get_params() == m.get_params() and repr(c) == repr(m)
    with pytest.raises(SkNotFittedError):
        check_is_fitted(m)
    with pytest.raises(SkNotFittedError):
        m.predict(24)
    with pytest.raises(RuntimeError):         # also a RuntimeError
        m.predict(24)
    m.fit(series)
    check_is_fitted(m)
    m2 = pickle.loads(pickle.dumps(m))
    np.testing.assert_array_equal(m.predict(48).forecast.to_numpy(), m2.predict(48).forecast.to_numpy())
    assert not hasattr(clone(m), '_est') and not hasattr(clone(m), '_cut')   # clone is unfitted


def test_version_is_defined_once():
    """The package version comes from caramelab.__version__; the citation file must state the same one."""
    import caramelab
    root = Path(__file__).resolve().parents[1]
    assert re.search(r'^version: (\S+)$', (root / 'CITATION.cff').read_text(), re.M).group(1) == caramelab.__version__
    assert 'dynamic = ["version"]' in (root / 'pyproject.toml').read_text()
