"""Per-series summaries (forecast_many, describe_series, forecast_diagnostics) and the shared series profile."""
import numpy as np
import pandas as pd
import pytest

from caramelab.affogato.profile import series_profile          # identical in both models (see test_models)
from conftest import make_series

pytestmark = pytest.mark.filterwarnings('ignore')


def long_table(n=3, days=420):
    rows = []
    for k in range(n):
        y = make_series(days, seed=k)
        rows.append(pd.DataFrame({'id': f's{k}', 'timestamp': y.index, 'value': y.to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def test_summary_off_on_same_forecasts_and_one_row_per_series(K):
    df = long_table()
    bad = pd.DataFrame({'id': 'short', 'timestamp': pd.date_range('2024-01-01', periods=10, freq='h'),
                        'value': 1.0})
    df = pd.concat([df, bad], ignore_index=True)
    a = K.M.forecast_many(df, horizon=K.H, errors='skip')
    b, summ = K.M.forecast_many(df, horizon=K.H, errors='skip', enable_entity_summary=True, run_id='r1')
    pd.testing.assert_frame_equal(a, b)
    assert list(summ.columns) == K.summary.columns(K.name)
    assert sorted(summ.entity_id) == ['s0', 's1', 's2', 'short']
    f = summ.set_index('entity_id')
    assert f.loc['short', 'status'] == 'failed' and f.loc['short', 'reason']
    assert (f.drop('short').status == 'ok').all()
    assert (summ.run_id == 'r1').all() and summ.summary_key.is_unique


def test_summary_parallel_matches_serial(K):
    df = long_table(4)
    a, sa = K.M.forecast_many(df, horizon=K.H, enable_entity_summary=True)
    b, sb = K.M.forecast_many(df, horizon=K.H, enable_entity_summary=True, n_jobs=2)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(sa.sort_values('entity_id').reset_index(drop=True),
                                  sb.sort_values('entity_id').reset_index(drop=True))


def test_dictionary_covers_every_column(K):
    d = K.summary.data_dictionary(K.name)
    assert set(K.summary.columns(K.name)) <= set(d.column)
    assert d.description.str.len().min() > 10


def test_describe_series_read_only_and_idempotent_key(K):
    y = make_series(420)
    m = K.Model().fit(y)
    f0 = m.predict(K.H)
    r1 = m.describe_series(horizon=K.H, entity_id='x', run_id='a')
    r2 = m.describe_series(horizon=K.H, entity_id='x', run_id='b')
    pd.testing.assert_frame_equal(f0, m.predict(K.H))
    assert r1['summary_key'] == r2['summary_key'] and r1['status'] == 'ok'
    assert r1['model_fields_status'] == 'ok'
    d = m.forecast_diagnostics(K.H)
    assert len(d) == K.H // 24 and (d.lead_day.to_numpy() == np.arange(1, K.H // 24 + 1)).all()
    assert np.allclose(d.daily_total.to_numpy(), f0.groupby('lead_day').forecast.sum().to_numpy())
    other = K.Model(n_analogues=7).fit(y).describe_series(horizon=K.H, entity_id='x')
    assert other['config_fingerprint'] != r1['config_fingerprint'] and other['summary_key'] != r1['summary_key']


def test_profile_is_causal():
    y = make_series(500)
    cut = y.index[0] + pd.Timedelta(days=430)
    a = series_profile(y, as_of=cut)
    z = y.copy()
    z[z.index >= cut] = z[z.index >= cut] * 7 + 3          # change everything at or after as_of
    b = series_profile(z, as_of=cut)
    c = series_profile(y[y.index < cut + pd.Timedelta(days=40)], as_of=cut)
    for k in a:
        for other in (b, c):
            va, vb = a[k], other[k]
            if isinstance(va, float) and np.isnan(va):
                assert isinstance(vb, float) and np.isnan(vb), k
            else:
                assert va == vb, k


def test_earlier_as_of_is_partial_with_profile_only(K):
    y = make_series(420)
    m = K.Model().fit(y)
    r = m.describe_series(as_of=y.index[0] + pd.Timedelta(days=300))
    assert r['status'] == 'partial' and r['model_fields_status'].startswith('not available')
    assert r['profile_status'] == 'ok' and np.isnan(r['fd_ok_share'])
    assert r['n_observations'] == 300 * 24


def test_invalid_profile_input_is_reported_not_raised():
    p = series_profile(pd.Series([1.0, 2.0], index=pd.to_datetime(['2024-01-01 00:00', '2024-01-01 00:30'])))
    assert p['profile_status'] == 'invalid_input' and p['profile_reason']
