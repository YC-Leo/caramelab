"""Adaptive annual memory: off by default, exact native behaviour when unused, persisted establishment."""
import numpy as np
import pandas as pd
import pytest

from caramelab.affogato import Affogato
from conftest import make_series

pytestmark = pytest.mark.filterwarnings('ignore')


def yearly(days=800, seed=0):
    y = make_series(days, seed=seed)
    doy = y.index.day_of_year.to_numpy()
    return y * (1 + .5 * (np.abs(doy - 182) < 60))


@pytest.fixture(scope='module')
def fitted(K):
    """Models fitted once per model and shared by the tests below (fitting is read-only for predictions)."""
    y = yearly()
    return dict(native=K.Model().fit(y), auto=K.Model(annual_memory='auto').fit(y), force=K.Model(**K.annual_force).fit(y))


def same(K, a, b):
    for meth in ('predict', K.intervals, 'predict_peak'):
        pd.testing.assert_frame_equal(getattr(a, meth)(K.H), getattr(b, meth)(K.H), check_exact=True)


def test_default_is_off(K, fitted):
    m = fitted['native']
    assert m.config.annual_memory == 'off' and m.annual_report().empty


def test_force_without_prior_year_is_exact_native(K):
    y = make_series(300)                                          # under a year: no annual support anywhere
    same(K, K.Model().fit(y), K.Model(**K.annual_force).fit(y))


def test_force_with_support_changes_forecast_and_round_trips(K, fitted, tmp_path):
    a, b = fitted['native'], fitted['force']
    assert not a.predict(K.H).forecast.equals(b.predict(K.H).forecast)
    b.save(tmp_path / 'm')
    same(K, b, K.Model.load(tmp_path / 'm'))


def test_auto_report_and_persistence(K, fitted, tmp_path):
    m = fitted['auto']
    rep = m.annual_report()
    assert len(rep) and {'lead_group', 'weight', 'accepted', 'reason'} <= set(rep.columns)
    r = m.describe_series(horizon=K.H)
    assert r['annual_mode'] == 'auto' and isinstance(r['annual_reasons'], str) and r['annual_reasons']
    m.save(tmp_path / 'm')
    loaded = K.Model.load(tmp_path / 'm')
    pd.testing.assert_frame_equal(rep, loaded.annual_report())
    same(K, m, loaded)


def test_auto_rejected_is_exact_native(K):
    y = make_series(800, seed=3)                                  # no annual pattern: nothing should be accepted
    m = K.Model(annual_memory='auto').fit(y)
    if not m.annual_report().get('accepted', pd.Series(dtype=bool)).any():
        same(K, K.Model().fit(y), m)


def test_invalid_annual_settings(K):
    with pytest.raises(ValueError, match='annual_memory must be'):
        K.Model(annual_memory='sometimes')


def test_affogato_annual_and_season_terms_are_exclusive():
    with pytest.raises(ValueError, match='annual_memory cannot be combined'):
        Affogato(annual_memory='auto', use_season=True)
