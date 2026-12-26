"""External inputs: the no-look-ahead rules (both models), then each model's own mechanism.

The data contract and feature views (exog.py) are identical in both models; Affogato adds the inputs to its daily
regression, Crepe uses them in retrieval and in a gated level correction, so most behaviour is model-specific."""
import numpy as np
import pandas as pd
import pytest

from caramelab.affogato import Affogato
from caramelab.affogato.exog import ExogTable, calendar_flags        # identical in both models
from caramelab.affogato.validation import InputError
from caramelab.crepe import Crepe
from caramelab.crepe.validation import InputError as CrepeInputError
from cases import cut, weather_case
from conftest import SPECS


def fit(K, y, obs, fc, **kw):
    """Fit with external inputs; settings starting with exog_ (except exog_variables) go to the constructor."""
    params = {k: kw.pop(k) for k in list(kw) if k.startswith('exog_') and k != 'exog_variables'}
    kw.setdefault('exog_variables', ['temp'])
    return K.Model(**params).fit(y, exog=obs, exog_forecasts=fc, **kw)


def cfit(y, obs, fc, **kw):
    return fit(SPECS['crepe'], y, obs, fc, **kw)


@pytest.fixture(scope='module')
def case(K):
    return weather_case(K.name)


@pytest.fixture(scope='module')
def a_case():
    return weather_case('affogato')


@pytest.fixture(scope='module')
def c_case():
    return weather_case('crepe')


@pytest.fixture(scope='module')
def c_known(c_case):
    return cut(*c_case, '2024-03-31')


# ---------------------------------------------------------------- no look-ahead and read-only, both models
def test_forecasts_issued_after_the_issue_day_are_never_used(K, case):
    y, obs, fc_all = case
    issue = pd.Timestamp('2024-03-31')
    y0, obs0, fc0 = cut(y, obs, fc_all, issue)
    a = fit(K, y0, obs0, fc0).predict(K.H)
    late = fc_all[pd.DatetimeIndex(fc_all.issued_at) > issue].copy()
    late['temp'] = 1e6
    b = fit(K, y0, obs0, pd.concat([fc0, late])).predict(K.H)
    pd.testing.assert_frame_equal(a, b)


def test_future_observations_are_never_used(K, case):
    y, obs, fc_all = case
    issue = pd.Timestamp('2024-03-31')
    y0, obs0, fc0 = cut(y, obs, fc_all, issue)
    a = fit(K, y0, obs0, fc0).predict(K.H)
    fut = obs[obs.index >= issue + pd.Timedelta(days=1)] * 0 + 1e6
    b = fit(K, y0, pd.concat([obs0, fut]), fc0).predict(K.H)
    pd.testing.assert_frame_equal(a, b)


def test_predict_time_forecasts_do_not_change_the_model(K, case):
    y, obs, fc_all = case
    issue = pd.Timestamp('2024-03-31')
    y0, obs0, fc0 = cut(y, obs, fc_all, issue)
    old = fc0[pd.DatetimeIndex(fc0.issued_at) < issue]
    newest = fc0[pd.DatetimeIndex(fc0.issued_at) == issue]
    m = fit(K, y0, obs0, old)
    before = m.predict(K.H)
    with_new = m.predict(K.H, exog_forecasts=newest)
    pd.testing.assert_frame_equal(with_new, fit(K, y0, obs0, fc0).predict(K.H))
    pd.testing.assert_frame_equal(m.predict(K.H), before)


def test_time_zones_are_aligned_to_the_target(K):
    y, obs, fc = weather_case(K.name, days=420, tz='America/New_York')
    y0, obs0, fc0 = cut(y, obs, fc, '2024-01-31')
    a = fit(K, y0, obs0, fc0).predict(K.H)
    fc_utc = fc0.assign(timestamp=pd.DatetimeIndex(fc0.timestamp).tz_convert('UTC'))
    b = fit(K, y0, obs0.tz_convert('UTC'), fc_utc).predict(K.H)
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(K.M.InputError, match='time-zone'):
        fit(K, y0, obs0.tz_localize(None), fc0)


def test_deterministic(K, case):
    y, obs, fc = cut(*case, '2024-03-31')
    pd.testing.assert_frame_equal(fit(K, y, obs, fc).predict(K.H), fit(K, y, obs, fc).predict(K.H))


# ---------------------------------------------------------------- Affogato
def test_affogato_no_inputs_is_the_univariate_model(a_case):
    y, obs, fc = cut(*a_case, '2024-03-31')
    a = Affogato().fit(y).predict(168)
    b = Affogato(exog_alpha=5.0, exog_min_rho=0.3).fit(y).predict(168)
    pd.testing.assert_frame_equal(a, b)
    assert Affogato().fit(y).exog_diagnostics().empty


def test_affogato_inputs_change_forecasts_and_are_reported(a_case):
    y, obs, fc = cut(*a_case, '2024-03-31')
    m = Affogato().fit(y, exog=obs, exog_forecasts=fc, exog_variables=['temp', 'noise'])
    p = m.predict(168)
    u = Affogato().fit(y).predict(168)
    assert (p.status == 'ok').all()
    assert not np.allclose(p.forecast, u.forecast)
    assert (p.forecast >= 0).all()
    d = m.exog_diagnostics(168)
    t = d[d.variable == 'temp']
    assert t.used.all() and (t.relevance > 0.1).all()
    assert set(d.variable) == {'temp', 'noise'} and (d.stage == 'regression').all()


def test_affogato_irrelevant_input_is_left_out(a_case):
    y, obs, fc = cut(*a_case, '2024-03-31')
    m = Affogato().fit(y, exog=obs, exog_forecasts=fc, exog_variables=['noise'])
    d = m.exog_diagnostics(168)
    # the screen is a threshold on a noisy statistic: pure noise is usually, not always, left out
    assert (~d.used).sum() >= 5
    assert (d.used == (d.relevance >= 0.1)).all()
    p, u = m.predict(168), Affogato().fit(y).predict(168)
    out = d.lead_day[~d.used].tolist()
    sel = p.lead_day.isin(out).to_numpy()
    np.testing.assert_allclose(p.forecast[sel], u.forecast[sel], rtol=1e-9)


def test_affogato_relevance_switch_off_keeps_every_input(a_case):
    y, obs, fc = cut(*a_case, '2024-03-31')
    d = Affogato(exog_relevance=False).fit(y, exog=obs, exog_forecasts=fc,
                                             exog_variables=['noise']).exog_diagnostics(168)
    assert d.used.all()


def test_affogato_lead_uses_only_forecasts_at_least_that_old(a_case):
    """Day t at lead L uses forecasts issued on or before t - L: removing the lead-1 issue changes only lead 1."""
    y, obs, fc_all = a_case
    issue = pd.Timestamp('2024-03-31')
    y0, obs0, fc0 = cut(y, obs, fc_all, issue)
    m = Affogato().fit(y0, exog=obs0, exog_forecasts=fc0, exog_variables=['temp'])
    a = m.predict(168)
    tgt = pd.DatetimeIndex(fc0.timestamp).normalize()
    drop = np.asarray((pd.DatetimeIndex(fc0.issued_at) == issue) & (tgt == issue + pd.Timedelta(days=1)))
    alt = fc0[~drop].copy()
    alt.loc[:, 'temp'] = alt.temp.to_numpy()
    b = Affogato().fit(y0, exog=obs0, exog_forecasts=alt, exog_variables=['temp']).predict(168)
    same = np.isclose(a.forecast, b.forecast)
    assert same[a.lead_day.to_numpy() >= 2].all()
    assert not same[a.lead_day.to_numpy() == 1].all()


def test_affogato_missing_forecasts_are_neutral_and_flagged(a_case):
    y, obs, fc_all = a_case
    y0, obs0, fc0 = cut(y, obs, fc_all, '2024-03-31')
    keep = pd.DatetimeIndex(fc0.timestamp) < pd.Timestamp('2024-04-04')
    m = Affogato().fit(y0, exog=obs0, exog_forecasts=fc0[np.asarray(keep)], exog_variables=['temp'])
    p = m.predict(168)
    assert np.isfinite(p.forecast).all()
    assert set(p.status[p.lead_day >= 4]) == {'ok_exog_missing'}
    assert set(p.status[p.lead_day <= 3]) == {'ok'}
    q = m.predict_quantiles(168)
    assert q.loc[q.lead_day >= 4, 'q50'].notna().all()


def test_affogato_older_vintage_fills_a_missing_issue(a_case):
    """When the lead-L issue is missing, the newest older issue of that hour is used (never a newer one)."""
    y, obs, fc_all = a_case
    issue = pd.Timestamp('2024-03-31')
    y0, obs0, fc0 = cut(y, obs, fc_all, issue)
    no_latest = fc0[pd.DatetimeIndex(fc0.issued_at) < issue]
    p = Affogato().fit(y0, exog=obs0, exog_forecasts=no_latest, exog_variables=['temp']).predict(168)
    assert set(p.status[p.lead_day <= 6]) == {'ok'}              # older issues still cover days 1-6
    assert set(p.status[p.lead_day == 7]) == {'ok_exog_missing'}


def test_affogato_too_few_input_days_falls_back_to_native_features(a_case):
    y, obs, fc_all = a_case
    y0, obs0, fc0 = cut(y, obs, fc_all, '2024-03-31')
    recent = fc0[pd.DatetimeIndex(fc0.issued_at) >= pd.Timestamp('2024-03-20')]
    m = Affogato().fit(y0, exog=obs0, exog_forecasts=recent, exog_variables=['temp'])
    d = m.exog_diagnostics(168)
    assert d.native_only.all()
    pd.testing.assert_series_equal(m.predict(168).forecast, Affogato().fit(y0).predict(168).forecast,
                                   check_exact=False, rtol=1e-9)


def test_affogato_update_with_new_inputs_equals_fresh_fit(a_case):
    y, obs, fc_all = a_case
    y0, obs0, fc0 = cut(y, obs, fc_all, '2024-03-31')
    y1, obs1, fc1 = cut(y, obs, fc_all, '2024-04-14')
    m = Affogato().fit(y0, exog=obs0, exog_forecasts=fc0, exog_variables=['temp'])
    new = lambda a, b: a[~a.index.isin(b.index)]
    m.update(new(y1, y0), exog=new(obs1, obs0),
             exog_forecasts=fc1[pd.DatetimeIndex(fc1.issued_at) > pd.Timestamp('2024-03-31')], refit=True)
    fresh = Affogato().fit(y1, exog=obs1, exog_forecasts=fc1, exog_variables=['temp'])
    pd.testing.assert_frame_equal(m.predict(168), fresh.predict(168))


def test_affogato_save_load_roundtrip_with_inputs(a_case, tmp_path):
    y, obs, fc_all = a_case
    y0, obs0, fc0 = cut(y, obs, fc_all, '2024-03-31')
    hol = ['2023-12-25', '2024-01-01', '2024-04-01', '2024-05-27']
    m = Affogato().fit(y0, holidays=hol, exog=obs0, exog_forecasts=fc0, exog_variables=['temp', 'noise'])
    m.save(tmp_path / 'm')
    r = Affogato.load(tmp_path / 'm')
    pd.testing.assert_frame_equal(m.predict(168), r.predict(168))
    pd.testing.assert_frame_equal(m.exog_diagnostics(168), r.exog_diagnostics(168))
    Affogato().fit(y0).save(tmp_path / 'm')                       # overwriting with a plain model clears inputs
    assert not (tmp_path / 'm' / 'exog').exists()
    pd.testing.assert_frame_equal(Affogato.load(tmp_path / 'm').predict(168), Affogato().fit(y0).predict(168))


def test_affogato_variable_types_known_binary_categorical_cyclical():
    y, obs, fc = weather_case('affogato', days=420)
    idx = obs.index
    rng = np.random.default_rng(3)
    obs = obs.assign(promo=np.repeat(rng.integers(0, 2, len(idx) // 24), 24),
                     regime=np.repeat(rng.choice(['a', 'b', 'c'], len(idx) // 24), 24),
                     doy=np.asarray(idx.day_of_year, float))
    spec = {'temp': 'continuous', 'promo': {'type': 'binary', 'source': 'known'},
            'regime': {'type': 'categorical', 'source': 'known'},
            'doy': {'type': 'cyclical', 'source': 'known', 'period': 365.25}}
    y0, obs0, fc0 = cut(y, obs, fc, '2024-01-31')
    known_future = obs[(obs.index >= pd.Timestamp('2024-02-01'))][['promo', 'regime', 'doy']]
    m = Affogato().fit(y0, exog=pd.concat([obs0, known_future]), exog_forecasts=fc0, exog_variables=spec)
    p = m.predict(168)
    assert (p.status == 'ok').all() and np.isfinite(p.forecast).all()
    assert set(m.exog_diagnostics().variable) == {'temp', 'promo', 'regime', 'doy'}


def test_affogato_calendar_flags():
    d = pd.date_range('2024-11-25', '2024-12-02')
    f = calendar_flags(d, ['2024-11-28'])                        # Thursday
    tab = pd.DataFrame(f, index=d, columns=['holiday', 'pre', 'post', 'bridge'])
    assert tab.loc['2024-11-28', 'holiday'] == 1 and tab.loc['2024-11-27', 'pre'] == 1
    assert tab.loc['2024-11-29', 'post'] == 1 and tab.loc['2024-11-29', 'bridge'] == 1
    assert tab.loc['2024-12-02'].sum() == 0


def test_affogato_calendar_block_needs_holidays(a_case):
    y, obs, fc = cut(*a_case, '2024-03-31')
    m = Affogato().fit(y, exog=obs, exog_forecasts=fc, exog_variables=['temp'])
    assert 'calendar' not in set(m.exog_diagnostics().variable)
    m = Affogato().fit(y, holidays=['2024-01-01', '2024-05-27'], exog=obs, exog_forecasts=fc,
                         exog_variables=['temp'])
    assert 'calendar' in set(m.exog_diagnostics().variable)
    m = Affogato(exog_calendar=False).fit(y, holidays=['2024-01-01'], exog=obs, exog_forecasts=fc,
                                            exog_variables=['temp'])
    assert 'calendar' not in set(m.exog_diagnostics().variable)


@pytest.mark.parametrize('kw, msg', [
    (dict(exog_forecasts='fc', exog_variables=['temp']), 'need exog'),
    (dict(exog='obs', exog_variables=['temp']), 'source="forecast"'),
    (dict(exog='obs', exog_forecasts='fc', exog_variables=['wind']), 'no observed history'),
    (dict(exog='obs', exog_forecasts='fc', exog_variables={'temp': 'spline'}), 'type must be'),
    (dict(exog='obs', exog_forecasts='fc', exog_variables={'temp': {'type': 'cyclical'}}), 'period'),
    (dict(exog='obs', exog_forecasts='late', exog_variables=['temp']), 'issued after'),
    (dict(exog='obs', exog_forecasts='nocols', exog_variables=['temp']), 'issued_at and timestamp'),
])
def test_affogato_invalid_inputs(a_case, kw, msg):
    y, obs, fc = cut(*a_case, '2024-03-31')
    sub = dict(obs=obs, fc=fc, late=fc.assign(issued_at=pd.DatetimeIndex(fc.timestamp) + pd.Timedelta(days=1)),
               nocols=fc.drop(columns=['issued_at']))
    kw = {k: (sub[v] if isinstance(v, str) else v) for k, v in kw.items()}
    with pytest.raises(InputError, match=msg):
        Affogato().fit(y, **kw)


def test_affogato_invalid_settings_and_wrong_use(a_case):
    y, obs, fc = cut(*a_case, '2024-03-31')
    with pytest.raises(ValueError, match='exog_alpha'):
        Affogato(exog_alpha=0)
    with pytest.raises(ValueError, match='exog_min_rho'):
        Affogato(exog_min_rho=1.5)
    m = Affogato().fit(y)
    with pytest.raises(InputError, match='without external inputs'):
        m.predict(168, exog_forecasts=fc)
    with pytest.raises(InputError, match='without external inputs'):
        m.update(y.iloc[-24:].set_axis(y.index[-24:] + pd.Timedelta(days=1)), exog=obs)


def test_affogato_short_input_history_is_rejected(a_case):
    y, obs, fc = cut(*a_case, '2024-03-31')
    with pytest.raises(InputError, match='fewer than 10'):
        Affogato().fit(y, exog=obs.iloc[-24 * 5:], exog_forecasts=fc, exog_variables=['temp'])


def test_affogato_table_rejects_unknown_frame_types():
    with pytest.raises(InputError):
        ExogTable(['temp'], exog=np.zeros((5, 1)))


# ---------------------------------------------------------------- Crepe
def test_crepe_no_inputs_is_the_univariate_model(c_known):
    y, obs, fc = c_known
    a = Crepe().fit(y).predict(48)
    b = Crepe(exog_weight=1.0, exog_correction=False).fit(y).predict(48)
    pd.testing.assert_frame_equal(a, b)
    d = Crepe().fit(y).exog_diagnostics()
    assert d.empty


def test_crepe_switching_both_mechanisms_off_is_the_univariate_model(c_known):
    y, obs, fc = c_known
    a = cfit(y, obs, fc, exog_weight=0.0, exog_correction=False).predict(48)
    pd.testing.assert_frame_equal(a, Crepe().fit(y).predict(48))


def test_crepe_inputs_change_forecasts_and_are_reported(c_known):
    y, obs, fc = c_known
    m = cfit(y, obs, fc, exog_variables=['temp', 'noise'], retrieval_variables=['temp'])
    p = m.predict(48)
    assert (p.status == 'ok').all() and (p.forecast >= 0).all()
    assert not np.allclose(p.forecast, Crepe().fit(y).predict(48).forecast)
    d = m.exog_diagnostics(48)
    r = d[d.stage == 'retrieval']
    assert r.variable.tolist() == ['temp', 'temp'] and r.lead_day.tolist() == [1, 2] and (r.effect == 1).all()
    c = d[d.stage == 'correction']
    assert c.lead_day.tolist() == [1, 2] and (c.train_rows >= 60).all() and (c.variable == 'all').all()
    assert np.isfinite(c.r_hat).all()


def test_crepe_retrieval_only_and_correction_only(c_known):
    y, obs, fc = c_known
    u = Crepe().fit(y).predict(48).forecast
    r = cfit(y, obs, fc, exog_correction=False).predict(48).forecast
    c = cfit(y, obs, fc, exog_weight=0.0).predict(48).forecast
    assert not np.allclose(r, u) and not np.allclose(c, u)
    # the correction only rescales each day of the univariate forecast
    ratio = (c / u).to_numpy().reshape(2, 24)
    np.testing.assert_allclose(ratio, ratio[:, :1] * np.ones((1, 24)), rtol=1e-9)


def test_crepe_irrelevant_retrieval_variable_gets_no_weight(c_known):
    y, obs, fc = c_known
    m = cfit(y, obs, fc, exog_variables=['noise'], exog_correction=False)
    w = m.exog_diagnostics()
    assert (w.stage == 'retrieval').all() and (w.relevance < 0.1).all() and (w.effect == 0).all() and not w.used.any()
    pd.testing.assert_frame_equal(m.predict(48), Crepe().fit(y).predict(48))


def test_crepe_relevance_off_weights_every_variable(c_known):
    y, obs, fc = c_known
    w = cfit(y, obs, fc, exog_variables=['noise'], exog_relevance=False).exog_diagnostics()
    assert (w[w.stage == 'retrieval'].effect == 1).all()


def test_crepe_missing_forecasts_are_flagged(c_case):
    y, obs, fc_all = c_case
    y0, obs0, fc0 = cut(y, obs, fc_all, '2024-03-31')
    keep = pd.DatetimeIndex(fc0.timestamp) < pd.Timestamp('2024-04-02')
    p = cfit(y0, obs0, fc0[np.asarray(keep)]).predict(48)
    assert np.isfinite(p.forecast).all()
    assert set(p.status[p.lead_day == 1]) == {'ok'}
    assert set(p.status[p.lead_day == 2]) == {'ok_exog_missing'}


def test_crepe_save_load_roundtrip_with_inputs(c_case, tmp_path):
    y, obs, fc_all = c_case
    y0, obs0, fc0 = cut(y, obs, fc_all, '2024-03-31')
    hol = ['2023-12-25', '2024-01-01', '2024-04-01', '2024-05-27']
    m = Crepe().fit(y0, holidays=hol, exog=obs0, exog_forecasts=fc0, exog_variables=['temp', 'noise'],
                          retrieval_variables=['temp'])
    m.save(tmp_path / 'm')
    r = Crepe.load(tmp_path / 'm')
    pd.testing.assert_frame_equal(m.predict(48, scenarios=True), r.predict(48, scenarios=True))
    pd.testing.assert_frame_equal(m.predict_peak(48), r.predict_peak(48))
    Crepe().fit(y0).save(tmp_path / 'm')
    assert not (tmp_path / 'm' / 'exog').exists()


def test_crepe_update_then_save_load_reproduces(c_case, tmp_path):
    y, obs, fc_all = c_case
    y0, obs0, fc0 = cut(y, obs, fc_all, '2024-03-31')
    y1, obs1, fc1 = cut(y, obs, fc_all, '2024-04-14')
    m = cfit(y0, obs0, fc0)
    new = lambda a, b: a[~a.index.isin(b.index)]
    m.update(new(y1, y0), exog=new(obs1, obs0),
             exog_forecasts=fc1[pd.DatetimeIndex(fc1.issued_at) > pd.Timestamp('2024-03-31')], refit=False)
    p = m.predict(48)
    assert p.issue_date.iloc[0] == pd.Timestamp('2024-04-14') and (p.status == 'ok').all()
    m.save(tmp_path / 'u')
    pd.testing.assert_frame_equal(Crepe.load(tmp_path / 'u').predict(48), p)


def test_crepe_scenarios_and_peak_with_inputs(c_known):
    y, obs, fc = c_known
    m = cfit(y, obs, fc)
    s = m.predict(48, scenarios=True)
    assert (s.scenario_low <= s.forecast + 1e-9).all() and (s.forecast <= s.scenario_high + 1e-9).all()
    pk = m.predict_peak(48)
    assert len(pk) == 2 and pk.peak_hour.between(0, 23).all()


@pytest.mark.parametrize('kw, msg', [
    (dict(exog_variables=['temp'], retrieval_variables=['noise']), 'retrieval_variables must be'),
    (dict(exog_variables={'temp': 'continuous', 'flag': {'type': 'binary', 'source': 'known'}},
          retrieval_variables=['nothing']), 'retrieval_variables must be'),
])
def test_crepe_invalid_retrieval_variables(c_known, kw, msg):
    y, obs, fc = c_known
    obs = obs.assign(flag=0.0)
    with pytest.raises(CrepeInputError, match=msg):
        Crepe().fit(y, exog=obs, exog_forecasts=fc, **kw)


def test_crepe_invalid_settings_and_wrong_use(c_known):
    y, obs, fc = c_known
    for bad, msg in [(dict(exog_weight=-1), 'exog_weight'), (dict(exog_min_rho=1.0), 'exog_min_rho'),
                     (dict(exog_correction_alpha=0), 'exog_correction_alpha'),
                     (dict(exog_correction_min_days=400), 'exog_correction_min_days'),
                     (dict(exog_backtest_days=0), 'exog_backtest_days')]:
        with pytest.raises(ValueError, match=msg):
            Crepe(**bad)
    with pytest.raises(CrepeInputError, match='need exog'):
        Crepe().fit(y, exog_forecasts=fc, exog_variables=['temp'])
    with pytest.raises(CrepeInputError, match='retrieval_variables needs'):
        Crepe().fit(y, retrieval_variables=['temp'])
    m = Crepe().fit(y)
    with pytest.raises(CrepeInputError, match='without external inputs'):
        m.predict(48, exog_forecasts=fc)


def test_crepe_cached_rolling_updates_equal_a_rebuild(c_case):
    """Daily update() reuses the backtest of earlier days; the result must equal rebuilding the state from scratch
    with the same refit cuts (internal API used only to set those cuts)."""
    from caramelab.crepe.exog import ExogTable
    y, obs, fc_all = c_case
    y0, obs0, fc0 = cut(y, obs, fc_all, '2024-03-31')
    m = cfit(y0, obs0, fc0)
    m.predict(48)
    prev = pd.Timestamp('2024-03-31')
    for d in pd.date_range('2024-04-01', '2024-04-10'):
        new_fc = fc_all[pd.DatetimeIndex(fc_all.issued_at) == d]
        day = (y.index >= d) & (y.index < d + pd.Timedelta(days=1))
        m.update(y[day], exog=obs[(obs.index >= d) & (obs.index < d + pd.Timedelta(days=1))], exog_forecasts=new_fc,
                 refit=False)
        m.predict(48)
        prev = d
    y1, obs1, fc1 = cut(y, obs, fc_all, prev)
    t = ExogTable(['temp'], obs1, fc1, calendar=True)
    t.retrieval = ['temp']
    r = Crepe()._fit_with(y1, None, t, cut=m._cut, cuts=m._xcuts)
    pd.testing.assert_frame_equal(m.predict(48), r.predict(48))


def test_crepe_seven_days_with_inputs(c_known):
    m = cfit(*c_known)
    p = m.predict(168)
    assert len(p) == 168 and np.isfinite(p.forecast).all()
    pd.testing.assert_series_equal(p.forecast.iloc[:48], m.predict(48).forecast)
    assert set(p.status) <= {'ok', 'ok_exog_missing'}


@pytest.fixture(scope='module')
def known7():
    return cut(*weather_case('crepe', max_lead=7), '2024-03-31')


def test_crepe_correction_covers_lead_days_1_to_6_only(known7):
    m = cfit(*known7)
    d2 = m.exog_diagnostics(48).query("stage == 'correction'").reset_index(drop=True)
    assert list(d2.lead_day) == [1, 2]
    d7 = m.exog_diagnostics(168).query("stage == 'correction'").reset_index(drop=True)
    assert list(d7.lead_day) == [1, 2, 3, 4, 5, 6]
    pd.testing.assert_frame_equal(d7[d7.lead_day <= 2].reset_index(drop=True), d2)
    p7 = m.predict(168)
    p2 = m.predict(48)
    pd.testing.assert_series_equal(p7.forecast.iloc[:48], p2.forecast)
    assert np.isfinite(p7.forecast).all()


def test_crepe_correction_leads_setting(known7):
    m = cfit(*known7, exog_correction_leads=7)
    assert list(m.exog_diagnostics(168).query("stage == 'correction'").lead_day) == list(range(1, 8))
    m2 = cfit(*known7, exog_correction_leads=2)
    assert list(m2.exog_diagnostics(168).query("stage == 'correction'").lead_day) == [1, 2]
    for bad in (0, 8, 2.5, True):
        with pytest.raises(ValueError):
            Crepe(exog_correction_leads=bad)


def test_crepe_runup_is_horizon_consistent_and_leaves_day_one(known7):
    base = cfit(*known7)
    m = cfit(*known7, exog_runup_weight=0.25)
    a = m.predict(168)
    np.testing.assert_allclose(a.forecast.iloc[:24], base.predict(24).forecast)       # day 1 has no run-up
    pd.testing.assert_series_equal(a.forecast.iloc[:24], m.predict(24).forecast)
    b = m.predict(72)
    pd.testing.assert_series_equal(a.forecast.iloc[:72], b.forecast)
    with pytest.raises(ValueError):
        Crepe(exog_runup_weight=-1)


def test_crepe_day_level_retrieval_variables():
    y, obs, fc = weather_case('crepe', max_lead=7)
    days = obs.index.normalize()
    warm = (obs.temp.groupby(days).transform('mean') > 20).astype(float)               # c_known in advance here
    rnd = pd.Series(np.random.default_rng(3).integers(0, 2, len(days.unique())), index=days.unique())
    obs = obs.assign(warm=warm, rnd=rnd.reindex(days).to_numpy().astype(float),
                     hour_of_week=(obs.index.day_of_week * 24 + obs.index.hour).astype(float))
    y, past, fc = cut(y, obs, fc, '2024-03-31')
    future = obs[(obs.index >= '2024-04-01') & (obs.index < '2024-04-08')].copy()
    future[['temp', 'noise']] = np.nan                                                  # only c_known inputs ahead
    obs = pd.concat([past, future])
    spec = {'temp': 'continuous', 'warm': {'type': 'binary', 'source': 'known'},
            'rnd': {'type': 'categorical', 'source': 'known'},
            'hour_of_week': {'type': 'cyclical', 'source': 'known', 'period': 168}}
    plain = Crepe().fit(y, exog=obs, exog_forecasts=fc, exog_variables=spec, retrieval_variables=['temp'])
    m = Crepe().fit(y, exog=obs, exog_forecasts=fc, exog_variables=spec,
                          retrieval_variables=['temp', 'warm', 'rnd', 'hour_of_week'])
    d = m.exog_diagnostics().query("stage == 'retrieval'").set_index('variable')
    assert list(d.index) == ['temp', 'warm', 'rnd', 'hour_of_week']
    assert d.loc['warm', 'effect'] > 0 and d.loc['rnd', 'effect'] == 0                 # unrelated variable suppressed
    f = m.predict(48)
    assert np.isfinite(f.forecast).all() and not np.allclose(f.forecast, plain.predict(48).forecast)
    off = Crepe(exog_category_weight=0).fit(y, exog=obs, exog_forecasts=fc, exog_variables=spec,
                                                 retrieval_variables=['temp', 'warm', 'rnd', 'hour_of_week'])
    pd.testing.assert_series_equal(off.predict(48).forecast, plain.predict(48).forecast)
    only = Crepe().fit(y, exog=obs, exog_forecasts=fc, exog_variables=spec, retrieval_variables=['warm'])
    assert np.isfinite(only.predict(24).forecast).all()


def test_crepe_save_load_with_new_settings(known7, tmp_path):
    m = cfit(*known7, exog_runup_weight=0.25, exog_correction_leads=6)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a = m.predict(168)
        m.save(tmp_path / 'm')
        b = Crepe.load(tmp_path / 'm').predict(168)
    pd.testing.assert_frame_equal(a, b)


def test_crepe_seven_days_never_look_ahead():
    """At 168 h, with the run-up term and corrections for days 1-6: observations after the issue day and forecasts
    issued after it change nothing (also not the candidates' descriptors or the past-year backtest)."""
    import warnings
    y, obs, fc_all = weather_case('crepe', max_lead=7)
    issue = pd.Timestamp('2024-03-31')
    y0, obs0, fc0 = cut(y, obs, fc_all, issue)
    late = fc_all[pd.DatetimeIndex(fc_all.issued_at) > issue].copy()
    late['temp'] = 1e6
    fut = obs[obs.index >= issue + pd.Timedelta(days=1)] * 0 + 1e6
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        a = cfit(y0, obs0, fc0, exog_runup_weight=0.25).predict(168)
        b = cfit(y0, pd.concat([obs0, fut]), pd.concat([fc0, late]), exog_runup_weight=0.25).predict(168)
    pd.testing.assert_frame_equal(a, b)
