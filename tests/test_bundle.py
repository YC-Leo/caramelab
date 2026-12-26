"""predict_bundle (both models), and Crepe's scenario_coverage and weighted scenario bounds."""

import numpy as np
import pandas as pd
import pytest

from caramelab.crepe import Crepe, weighted_scenario_bounds
from caramelab.crepe.scenarios import validate_scenario_coverage
from cases import cut, weather_case
from conftest import make_series


def rows_equal(a, b):
    assert a.keys() == b.keys()
    for k in a:
        va, vb = a[k], b[k]
        if np.ndim(va) == 0 and np.ndim(vb) == 0 and pd.isna(va) and pd.isna(vb):     # NaN / NaT / None
            continue
        assert va == vb, k


def point(K, model, h, **kw):
    """What predict_bundle's forecast must equal: predict() with the same arguments."""
    return model.predict(h, **kw)


@pytest.fixture(scope='module')
def model(K):
    return K.Model().fit(make_series())


# ---------------------------------------------------------------- predict_bundle, both models
@pytest.mark.parametrize('horizon', [24, 'H'])
def test_bundle_matches_separate_calls(K, model, horizon):
    h = K.H if horizon == 'H' else horizon
    b = model.predict_bundle(h)
    assert isinstance(b, K.M.ForecastBundle) and isinstance(b, tuple) and len(b) == 3
    f, d, s = b
    pd.testing.assert_frame_equal(f, point(K, model, h))
    pd.testing.assert_frame_equal(d, model.forecast_diagnostics(h))
    rows_equal(s, model.describe_series(horizon=h))
    if K.name == 'crepe':
        pd.testing.assert_frame_equal(model.predict_bundle(h, scenarios=True).forecast, model.predict(h, scenarios=True))


def test_bundle_seven_days_alignment(K, model):
    f, d, s = model.predict_bundle(168)
    assert len(f) == 168 and list(d.lead_day) == list(range(1, 8)) and s['horizon_hours'] == 168
    assert (f.groupby('lead_day').size() == 24).all()
    pd.testing.assert_frame_equal(f.iloc[:24], model.predict_bundle(24).forecast)


def test_bundle_metadata_and_additive(K, model):
    s = model.predict_bundle(24, entity_id='zone-7', run_id='r1').summary
    assert s['entity_id'] == 'zone-7' and s['run_id'] == 'r1'
    rows_equal(model.predict_bundle(24, additive=False).summary, model.describe_series(horizon=24, additive=False))
    rows_equal(model.predict_bundle(24).summary, model.describe_series(horizon=24))


def test_bundle_read_only(K, model):
    before = point(K, model, K.H)
    model.predict_bundle(K.H, **({'scenario_coverage': 0.5} if K.name == 'crepe' else {}))
    pd.testing.assert_frame_equal(point(K, model, K.H), before)


def test_bundle_with_external_inputs(K):
    y, obs, fc = cut(*weather_case(K.name), '2024-03-31')
    m = K.Model().fit(y, exog=obs, exog_forecasts=fc)
    b = m.predict_bundle(K.H_short, exog_forecasts=fc)
    pd.testing.assert_frame_equal(b.forecast, point(K, m, K.H_short, exog_forecasts=fc))
    pd.testing.assert_frame_equal(b.diagnostics, m.forecast_diagnostics(K.H_short, exog_forecasts=fc))


def test_bundle_with_resolution(K):
    m = K.Model(target_resolution=1).fit(make_series())
    f = m.predict_bundle(48).forecast
    pd.testing.assert_frame_equal(f, point(K, m, 48))
    assert 'forecast_continuous' in f and np.allclose(f.forecast % 1, 0)
    m = K.Model(target_resolution=1, output_dtype='Int64').fit(make_series())
    f = m.predict_bundle(48).forecast
    pd.testing.assert_frame_equal(f, point(K, m, 48))
    assert str(f.forecast.dtype) == 'Int64'


@pytest.mark.parametrize('days', [10, 20])                       # 10: too short even for the series profile
def test_bundle_short_history(K, days):
    m = K.Model().fit(make_series(days=days))
    f, d, s = m.predict_bundle(48)
    pd.testing.assert_frame_equal(f, point(K, m, 48))
    assert set(f.status) <= {'fallback', 'insufficient_history'}


def test_bundle_ignores_future_data(K):
    y = make_series(days=420)
    c = y.index[-24 * 20]
    y2 = y.copy()
    y2[y2.index >= c] *= 50
    kw = {'scenarios': True, 'scenario_coverage': 0.8} if K.name == 'crepe' else {}
    a = K.Model().fit(y[y.index < c]).predict_bundle(K.H, **kw)
    b = K.Model().fit(y2[y2.index < c]).predict_bundle(K.H, **kw)
    pd.testing.assert_frame_equal(a.forecast, b.forecast)


def test_bundle_after_save_load(K, model, tmp_path):
    model.save(tmp_path / 'm')
    m2 = K.Model.load(tmp_path / 'm')
    pd.testing.assert_frame_equal(m2.predict_bundle(K.H).forecast, model.predict_bundle(K.H).forecast)


# ---------------------------------------------------------------- Crepe: scenario_coverage
@pytest.fixture(scope='module')
def crepe():
    return Crepe().fit(make_series())


def test_coverage_default_and_one_unchanged(crepe):
    a = crepe.predict(48, scenarios=True)
    pd.testing.assert_frame_equal(crepe.predict(48, scenarios=True, scenario_coverage=None), a)
    pd.testing.assert_frame_equal(crepe.predict(48, scenarios=True, scenario_coverage=1), a)
    pd.testing.assert_frame_equal(crepe.predict_scenarios(48, scenario_coverage=1.0), a)


def test_coverage_narrows_inside_envelope_and_point_unchanged(crepe):
    full = crepe.predict(48, scenarios=True)
    prev_lo, prev_hi = None, None
    for c in (0.3, 0.5, 0.8, 0.95):
        f = crepe.predict(48, scenarios=True, scenario_coverage=c)
        assert np.array_equal(f.forecast.to_numpy(), full.forecast.to_numpy())
        assert (f.scenario_low >= full.scenario_low - 1e-12).all() and (f.scenario_high <= full.scenario_high + 1e-12).all()
        assert (f.scenario_low <= f.scenario_high).all()
        if prev_lo is not None:                           # wider coverage never gives a narrower range
            assert (f.scenario_low <= prev_lo + 1e-12).all() and (f.scenario_high >= prev_hi - 1e-12).all()
        prev_lo, prev_hi = f.scenario_low.to_numpy(), f.scenario_high.to_numpy()
        if c == 0.3:                                      # a narrow coverage really narrows the range
            assert (prev_hi - prev_lo).sum() < (full.scenario_high - full.scenario_low).sum()


def test_coverage_without_scenarios_changes_nothing(crepe):
    pd.testing.assert_frame_equal(crepe.predict(48, scenario_coverage=0.5), crepe.predict(48))


@pytest.mark.parametrize('bad', [0, -0.1, 1.01, np.nan, np.inf, 'x'])
def test_coverage_invalid(crepe, bad):
    with pytest.raises(ValueError):
        crepe.predict(24, scenarios=True, scenario_coverage=bad)
    with pytest.raises(ValueError):
        crepe.predict_bundle(24, scenario_coverage=bad)


def test_coverage_with_resolution_contains_point_and_on_grid():
    f = Crepe(target_resolution=1).fit(make_series()).predict(48, scenarios=True, scenario_coverage=0.5)
    assert (f.scenario_low <= f.forecast).all() and (f.scenario_high >= f.forecast).all()
    assert np.allclose(f.scenario_low % 1, 0) and np.allclose(f.scenario_high % 1, 0)
    g = Crepe(target_resolution=1, output_dtype='Int64').fit(make_series()).predict(48, scenarios=True, scenario_coverage=0.5)
    assert str(g.scenario_low.dtype) == 'Int64'


def test_coverage_with_annual_memory():
    m = Crepe(annual_memory='force', annual_weight=.3).fit(make_series(days=800))
    full = m.predict(48, scenarios=True)
    f = m.predict(48, scenarios=True, scenario_coverage=0.8)
    assert np.array_equal(f.forecast.to_numpy(), full.forecast.to_numpy())
    assert (f.scenario_low >= full.scenario_low - 1e-12).all() and (f.scenario_high <= full.scenario_high + 1e-12).all()


def test_coverage_after_save_load_and_deterministic(crepe, tmp_path):
    crepe.save(tmp_path / 'm')
    m2 = Crepe.load(tmp_path / 'm')
    a = crepe.predict(48, scenarios=True, scenario_coverage=0.8)
    pd.testing.assert_frame_equal(m2.predict(48, scenarios=True, scenario_coverage=0.8), a)
    pd.testing.assert_frame_equal(crepe.predict(48, scenarios=True, scenario_coverage=0.8), a)


# ---------------------------------------------------------------- Crepe: weighted_scenario_bounds
def test_bounds_known_values():
    x = np.array([[1.], [2.], [3.], [4.]])
    lo, hi = weighted_scenario_bounds(x, [1, 1, 1, 1], 0.5)      # levels 0.25 and 0.75
    assert lo[0] == 1 and hi[0] == 3
    lo, hi = weighted_scenario_bounds(x, [0, 0, 0, 1], 0.9)      # all weight on one member
    assert lo[0] == 4 and hi[0] == 4
    lo, hi = weighted_scenario_bounds(x, [1, 1, 1, 1], 1.0)
    assert lo[0] == 1 and hi[0] == 4


def test_bounds_order_invariant_and_nan():
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=(12, 5)), rng.random(12)
    p = rng.permutation(12)
    a, b = weighted_scenario_bounds(x, w, .8), weighted_scenario_bounds(x[p], w[p], .8)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    x[:, 2] = np.nan
    lo, hi = weighted_scenario_bounds(x, w, .8)
    assert np.isnan(lo[2]) and np.isnan(hi[2]) and np.isfinite(lo[[0, 1, 3, 4]]).all()


def test_bounds_shape_mismatch():
    with pytest.raises(ValueError):
        weighted_scenario_bounds(np.ones((3, 24)), np.ones(4), .8)
    with pytest.raises(ValueError):
        weighted_scenario_bounds(np.ones(3), np.ones(3), .8)
    assert validate_scenario_coverage('0.5') == 0.5
