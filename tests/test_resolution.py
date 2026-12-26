"""Target resolution: the allocation and reconciliation functions (shared module, tested once) and the model
outputs (tested for both models). Synthetic series test software behaviour only."""
import numpy as np
import pandas as pd
import pytest

from caramelab.affogato import Affogato
from caramelab.affogato.resolution import (allocate_analogue, allocate_shape, daily_targets, infer_resolution,
                                           quantize_band, quantize_days, quantize_quantiles)   # identical in both models
from caramelab.crepe import Crepe
from cases import SHAPE

# [shared, once]
def counts(days=420, level=3.0, seed=0, start='2023-01-02', tz=None):
    rng = np.random.default_rng(seed)
    wk = np.where(pd.date_range(start, periods=days, freq='D').day_of_week >= 5, 0.7, 1.0)
    lam = level * wk[:, None] * SHAPE[None] / SHAPE.mean()
    idx = pd.date_range(start, periods=days * 24, freq='h', tz=tz)
    return pd.Series(rng.poisson(lam).ravel().astype(float), index=idx)


def test_flat_sub_unit_forecast_is_not_inflated_and_is_spread():
    X = np.full((1, 24), 0.6)                                       # continuous day total 14.4
    near = quantize_days(X, 1.0, 'nearest')[0]
    v = quantize_days(X, 1.0, 'horizon')[0]
    assert near.sum() == 24                                         # independent rounding: +66.7 %
    assert v.sum() == 14
    on = np.flatnonzero(v[0])
    assert on.min() < 4 and on.max() > 19                           # spread over the day, not the first 14 hours
    assert np.diff(np.r_[-1, np.flatnonzero(v[0] == 0), 24]).max() <= 4


@pytest.mark.parametrize('seed', range(5))
def test_shape_allocation_sums_exactly_and_stays_within_one_unit(seed):
    rng = np.random.default_rng(seed)
    X = rng.gamma(0.7, 2.0, (7, 24))
    for rec in ('horizon', 'day'):
        v, info = quantize_days(X, 1.0, rec)
        assert np.all(v == np.round(v)) and np.all(v >= 0)
        assert np.array_equal(v.sum(1).astype(int), info['target'])
        assert np.all(np.abs(v - X) < 1 + 1e-9)
    v, _ = quantize_days(X, 1.0, 'horizon')
    assert np.all(np.abs(np.cumsum(v.sum(1)) - np.cumsum(X.sum(1))) <= 0.5 + 1e-9)
    v, _ = quantize_days(X, 1.0, 'day')
    assert np.all(np.abs(v.sum(1) - X.sum(1)) <= 0.5 + 1e-9)


def test_shape_allocation_is_least_squares_optimal():
    rng = np.random.default_rng(3)
    x = rng.random(6) * 3
    T = int(np.floor(x.sum() + 0.5))
    n = allocate_shape(x, T, np.zeros(6, np.int64), np.full(6, 10, np.int64))
    import itertools
    best = min((np.sum((np.array(c) - x) ** 2), c) for c in itertools.product(range(5), repeat=6) if sum(c) == T)
    assert np.isclose(np.sum((n - x) ** 2), best[0])


def test_horizon_targets_do_not_depend_on_later_days():
    rng = np.random.default_rng(1)
    t = rng.random(7) * 30
    full = daily_targets(t, 'horizon')
    for k in range(1, 7):
        assert np.array_equal(daily_targets(t[:k], 'horizon'), full[:k])


def test_bounds_are_hard_and_infeasible_target_is_reported():
    X = np.full((1, 24), 3.3)
    v, info = quantize_days(X, 1.0, 'horizon', upper=2.5)          # grid values allowed: 0, 1, 2
    assert v.max() <= 2 and v.sum() == 48
    assert info['gap'][0] == 48 - 60                                # target from the clipped forecast (2.5 x 24)
    v, _ = quantize_days(np.full((1, 24), 0.2), 1.0, 'horizon', lower=1.0)
    assert np.all(v == 1)


def test_finer_increments_and_float_values():
    X = np.full((2, 24), 0.123456)
    v, _ = quantize_days(X, 0.1, 'horizon')
    assert np.allclose(v * 10, np.round(v * 10)) and v.dtype == np.float64
    assert abs(v.sum() - X.sum()) <= 0.05 + 1e-9
    assert repr(float(v[v > 0][0])) in ('0.1', '0.2')


def test_missing_clock_hour_gets_nothing_and_total_is_kept():
    X = np.full((1, 24), 1.4)
    valid = np.ones((1, 24), bool); valid[0, 2] = False
    v, info = quantize_days(X, 1.0, 'horizon', valid=valid)
    assert v[0, 2] == 0 and v.sum() == np.floor(1.4 * 23 + 0.5)


def test_analogue_allocation_keeps_the_past_zero_pattern():
    rng = np.random.default_rng(4)
    lam = np.r_[np.zeros(6), np.full(12, 2.0), np.full(6, 0.4)]
    A = rng.poisson(lam, (10, 24)).astype(float)
    w = np.full(10, 0.1)
    x = w @ A
    T = int(np.floor(x.sum() + 0.5))
    n = allocate_analogue(x, T, np.zeros(24, np.int64), np.full(24, 10 ** 6, np.int64), A, w)
    assert n.sum() == T and np.all(n[:6] == 0)                      # hours never active in the past days stay 0
    assert np.all(n >= A.min(0)) and np.all(n <= A.max(0) + 1)
    v, _ = quantize_days(x[None], 1.0, 'horizon', 'analogue', members=[A], weights=[w])
    assert v.sum() == T


def test_inference():
    rng = np.random.default_rng(0)
    assert infer_resolution(rng.poisson(4, 300)) == 1.0
    assert infer_resolution(np.round(rng.random(300) * 3, 1)) == 0.1
    assert infer_resolution(np.round(rng.random(300) * 3, 3).astype(np.float32)) == 0.001   # single precision
    assert infer_resolution(rng.random(300)) is None
    assert infer_resolution(np.zeros(300)) is None


def test_band_and_quantiles_on_the_grid():
    lo, hi = quantize_band(np.array([0.4, 2.2]), np.array([3.1, 2.6]), np.array([1.0, 3.0]), 1.0)
    assert np.array_equal(lo, [0, 2]) and np.array_equal(hi, [4, 3])
    Q = quantize_quantiles(np.array([[2.4, 2.45, 2.2]]), 1.0)
    assert np.all(np.diff(Q) >= 0)


def test_integer_resolution_output(K):
    y = counts()
    base = K.Model().fit(y).predict(K.H)
    assert list(base.columns) == ['forecast', 'lead_day', 'issue_date', 'status']   # default: unchanged
    m = K.Model(target_resolution=1).fit(y)
    f = m.predict(K.H)
    assert list(f.columns) == ['forecast', 'lead_day', 'issue_date', 'status', 'forecast_continuous']
    assert f.forecast.dtype == np.float64 and f.forecast_continuous.dtype == np.float64
    assert np.allclose(f.forecast_continuous, base.forecast)
    assert np.all(f.forecast == np.round(f.forecast)) and f.forecast.min() >= 0
    d = f.groupby('lead_day')[['forecast', 'forecast_continuous']].sum()
    assert np.all(np.abs(d.forecast.cumsum() - d.forecast_continuous.cumsum()) <= 0.5 + 1e-9)
    assert np.array_equal(m.predict(24).forecast.to_numpy(), f[f.lead_day == 1].forecast.to_numpy())


def test_schema_is_the_same_for_every_resolution(K):
    y = counts(level=40.0) * 0.1
    f1 = K.Model(target_resolution=1).fit(y).predict(24)
    f2 = K.Model(target_resolution=0.01).fit(y).predict(24)
    assert list(f1.columns) == list(f2.columns) and (f1.dtypes == f2.dtypes).all()


def test_int64_output_is_optional(K):
    y = counts()
    f = K.Model(target_resolution=1, output_dtype='Int64').fit(y).predict(24)
    assert str(f.forecast.dtype) == 'Int64' and f.forecast_continuous.dtype == np.float64
    with pytest.raises(ValueError):
        K.Model(target_resolution=0.5, output_dtype='Int64')
    with pytest.raises(ValueError):
        K.Model(output_dtype='Int64')


def test_auto_resolution_explicit_wins_and_warns_when_unknown(K):
    y = np.round(counts(level=30.0) * 0.1, 1)
    assert K.Model(target_resolution='auto').fit(y)._q == 0.1
    assert K.Model(target_resolution=0.5).fit(y)._q == 0.5
    rng = np.random.default_rng(0)
    yc = counts() + rng.random(len(counts())) * 0.37
    with pytest.warns(UserWarning):
        m = K.Model(target_resolution='auto').fit(yc)
    assert 'forecast_continuous' not in m.predict(24)


def test_invalid_settings(K):
    for kw in (dict(target_resolution=-1), dict(target_resolution='x'), dict(resolution_reconcile='round'),
               dict(target_resolution=1, lower_bound=0.2, upper_bound=0.5), dict(lower_bound=-1),
               dict(resolution_allocation='mode')):
        with pytest.raises(ValueError):
            K.Model(**kw)


def test_upper_bound_applies_to_both_outputs(K):
    y = counts(level=6.0)
    f = K.Model(target_resolution=1, upper_bound=4).fit(y).predict(24)
    assert f.forecast.max() <= 4 and f.forecast_continuous.max() <= 4


def test_save_load_keeps_resolution(K, tmp_path):
    y = np.round(counts(level=30.0) * 0.1, 1)
    m = K.Model(target_resolution='auto').fit(y)
    m.save(tmp_path / 'm')
    m2 = K.Model.load(tmp_path / 'm')
    assert m2._q == 0.1
    pd.testing.assert_frame_equal(m.predict(K.H), m2.predict(K.H))


def test_spring_forward_day_is_reconciled(K):
    y = counts(days=500, tz='America/New_York')
    y = y[~y.index.duplicated()]
    t = pd.Timestamp('2024-03-10', tz='America/New_York')
    m = K.Model(target_resolution=1).fit(y[y.index < t])
    f = m.predict(24)
    assert len(f) == 23
    assert abs(f.forecast.sum() - f.forecast_continuous.sum()) <= 0.5 + 1e-9


def test_predict_does_not_change_the_model(K):
    y = counts()
    m = K.Model(target_resolution=1).fit(y)
    a = m.predict(K.H); b = m.predict(K.H)
    pd.testing.assert_frame_equal(a, b)


def test_affogato_quantiles_on_the_grid_and_day_parts_add_up():
    y = counts()
    m = Affogato(target_resolution=1).fit(y)
    q = m.predict_quantiles(48)
    f = m.predict(48)
    ok = q.status == 'ok'
    for c in ('q10', 'q50', 'q90', 'forecast'):
        v = q.loc[ok, c].to_numpy(float)
        assert np.all(v == np.round(v))
    assert np.all(q.loc[ok, 'q10'] <= q.loc[ok, 'q50']) and np.all(q.loc[ok, 'q50'] <= q.loc[ok, 'q90'])
    assert np.isclose(q.forecast.sum(), f.forecast.sum())


def test_resolution_with_external_inputs(K):
    rng = np.random.default_rng(5)
    y = counts(days=500)
    idx = y.index
    temp = pd.Series(10 + 8 * np.sin(2 * np.pi * np.arange(len(idx)) / (24 * 365)) + rng.normal(0, 1, len(idx)), idx)
    obs = pd.DataFrame({'temp': temp})
    fc = pd.concat([pd.DataFrame({'issued_at': idx.normalize() - pd.Timedelta(days=L), 'timestamp': idx,
                                  'temp': temp.to_numpy() + rng.normal(0, .5 * L, len(idx))}) for L in range(1, 8)])
    kw = dict(exog=obs, exog_forecasts=fc, exog_variables=['temp'])
    a = K.Model().fit(y, **kw).predict(K.H)
    b = K.Model(target_resolution=1).fit(y, **kw).predict(K.H)
    assert np.allclose(a.forecast, b.forecast_continuous)
    assert np.all(b.forecast == np.round(b.forecast))
    d = b.groupby('lead_day')[['forecast', 'forecast_continuous']].sum()
    assert np.all(np.abs(d.forecast.cumsum() - d.forecast_continuous.cumsum()) <= 0.5 + 1e-9)


def test_auto_uses_only_the_last_week(K):
    y = counts(level=30.0).astype(float)
    t = y.index.max() - pd.Timedelta(days=7)
    older = y.index <= t
    y[older] = y[older] + 0.37                       # old history off any grid, last week whole counts
    assert K.Model(target_resolution='auto').fit(y)._q == 1.0
    y2 = np.round(counts(level=30.0) * 0.1, 1)
    y2[y2.index > t] = np.round(y2[y2.index > t] * 10) / 10 + 0.05    # last week on a 0.05 grid
    assert K.Model(target_resolution='auto').fit(y2)._q == 0.05


def test_auto_is_checked_again_on_update(K):
    y = np.round(counts(level=30.0) * 0.1, 1)
    cut = y.index[-24 * 9]
    m = K.Model(target_resolution='auto').fit(y[y.index < cut])
    assert m._q == 0.1
    later = y[y.index >= cut].round(0)               # precision changes to whole units
    m.update(later)
    assert m._q == 1.0
    f = m.predict(24)
    assert np.allclose(f.forecast.dropna() % 1, 0)


def test_auto_keeps_increment_through_a_quiet_week(K):
    y = counts(level=30.0)
    cut = y.index[-24 * 8]
    m = K.Model(target_resolution='auto').fit(y[y.index < cut])
    quiet = y[y.index >= cut] * 0                    # a week of zeros: nothing to tell the increment from
    m.update(quiet)
    assert m._q == 1.0


def test_crepe_scenarios_on_the_grid_and_contain_the_forecast():
    y = counts()
    for alloc in ('shape', 'analogue'):
        f = Crepe(target_resolution=1, resolution_allocation=alloc).fit(y).predict_scenarios(48)
        ok = f.status == 'ok'
        for c in ('forecast', 'scenario_low', 'scenario_high'):
            assert np.all(f.loc[ok, c] == np.round(f.loc[ok, c]))
        assert np.all(f.loc[ok, 'scenario_low'] <= f.loc[ok, 'forecast'])
        assert np.all(f.loc[ok, 'forecast'] <= f.loc[ok, 'scenario_high'])


def test_crepe_analogue_allocation_in_the_model():
    y = counts(level=1.0)
    a = Crepe(target_resolution=1, resolution_allocation='analogue').fit(y).predict(48)
    s = Crepe(target_resolution=1).fit(y).predict(48)
    assert np.allclose(a.forecast_continuous, s.forecast_continuous)
    assert np.isclose(a.groupby('lead_day').forecast.sum(), s.groupby('lead_day').forecast.sum()).all()
