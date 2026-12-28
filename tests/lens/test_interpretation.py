"""Interpretation rules: sample-size-aware shift cues, identifier-like columns, reason-specific sensitivity review."""
import warnings

import numpy as np
import pandas as pd
import pytest

from caramelab.lens import Budget, Sensitivity, Split, audit

LIGHT = dict(ambiguity=None, representation=None, sensitivity=None)


def _audit(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return audit(df, **{**LIGHT, **kw})


def _finding(report, engine, code):
    hits = [f for f in report.findings if f.engine == engine and f.code == code]
    return hits[0] if hits else None


def _issue_ids(report):
    return {i['id'] for i in report.assess()['issues']}


# ---------------------------------------------------------------- marginal shift (F2)

@pytest.mark.parametrize('kind', ['numeric', 'categorical'])
def test_no_shift_small_samples_rarely_flag_any_feature(kind):
    flagged = 0
    for seed in range(15):
        g = np.random.default_rng(seed)
        if kind == 'numeric':
            df = pd.DataFrame(g.normal(size=(120, 20)), columns=[f'x{i}' for i in range(20)])
        else:
            df = pd.DataFrame(g.choice(list('abc'), size=(120, 20)), columns=[f'x{i}' for i in range(20)])
        r = _audit(df, split=Split('iid'), budget=Budget(seed=seed))
        flagged += _finding(r, 'stability', 'marginal_shift').metrics['flags'] > 0
    # About 5% of datasets are expected to show any flag; before the fix it was every dataset.
    assert flagged <= 3


def _shifted(seed=1, n=400):
    g = np.random.default_rng(seed)
    df = pd.DataFrame(g.normal(size=(n, 20)), columns=[f'x{i}' for i in range(20)])
    late = np.arange(n) >= 3 * n // 4
    df.loc[late, 'x0'] += 1.5
    df['c'] = np.where(late, g.choice(list('ab'), n, p=[0.9, 0.1]), g.choice(list('ab'), n))
    df['when'] = pd.date_range('2024-01-01', periods=n, freq='D')
    return df


def test_real_shift_is_flagged_with_a_declared_time_order():
    r = _audit(_shifted(), roles={'time': 'when'}, deployment='future')
    t = r.tables['stability'].set_index('feature')
    assert r.metadata['sampling_basis'] == 'time_blocks'
    assert t.loc['x0', 'flag'] and t.loc['c', 'flag']
    assert t.drop(['x0', 'c']).flag.sum() <= 1


def test_explicit_partitions_without_a_sampling_unit_withhold_the_bound():
    df = _shifted().drop(columns='when')
    split = Split(reference=np.arange(200), discovery=np.arange(200, 300), evaluation=np.arange(300, 400))
    r = _audit(df, split=split)
    t = r.tables['stability'].set_index('feature')
    assert r.metadata['sampling_basis'] == 'undeclared'
    assert t.loc['x0', 'effect'] > 0.2 and t.loc['x0', 'shift_category'] == 'bound_withheld'
    assert not t.flag.any() and t.no_shift_bound.isna().all()
    assert _finding(r, 'stability', 'marginal_shift').metrics['threshold_met_unassessed'] >= 2


def test_shift_bound_shrinks_with_sample_size():
    def bound(n):
        g = np.random.default_rng(0)
        df = pd.DataFrame(g.normal(size=(n, 5)), columns=list('abcde'))
        return _audit(df, split=Split('iid')).tables['stability'].no_shift_bound.max()

    assert bound(120) > 0.2 > bound(4000)


def test_missing_rate_gap_uses_the_same_rule():
    flagged = 0
    for seed in range(15):
        g = np.random.default_rng(seed)
        x = g.normal(size=(120, 20))
        x[g.random(x.shape) < 0.3] = np.nan
        df = pd.DataFrame(x, columns=[f'x{i}' for i in range(20)])
        flagged += _finding(_audit(df, split=Split('iid'), budget=Budget(seed=seed)), 'stability',
                            'marginal_shift').metrics['flags'] > 0
    assert flagged <= 3


# ---------------------------------------------------------------- identifier-like columns (F3)

def _sorted_with_row_id(n=400, seed=2):
    g = np.random.default_rng(seed)
    df = pd.DataFrame(g.normal(size=(n, 5)), columns=list('abcde'))
    df['y'] = np.where(g.normal(size=n) + 0.3 * df.a > 0, 'pos', 'neg')
    df = df.sort_values('y', kind='stable').reset_index(drop=True)
    df['row_id'] = np.arange(n) + 1000
    df['code'] = [f'R{i:05d}' for i in g.permutation(n)]
    return df


def test_row_identifier_gets_a_review_cue():
    r = _audit(_sorted_with_row_id(), target='y', task='classification', split=Split('iid'))
    f = _finding(r, 'integrity', 'identifier_like')
    assert f is not None and f.priority == 'review'
    assert set(r.tables['identifier_like'].feature) == {'row_id', 'code'}
    assert 'identifier_columns' in _issue_ids(r)


def test_declared_metadata_and_ordinary_columns_do_not_trigger():
    df = _sorted_with_row_id().drop(columns='code')
    g = np.random.default_rng(3)
    df['count'] = g.integers(0, 20, len(df))            # repeated integers
    df['trend'] = np.linspace(0, 1, len(df)) + g.normal(0, 0.5, len(df))   # loosely ordered measurement
    r = _audit(df, target='y', task='classification', split=Split('iid'), roles={'metadata': ['row_id']})
    assert _finding(r, 'integrity', 'identifier_like') is None
    assert 'identifier_columns' not in _issue_ids(r)


def test_continuous_measurements_are_not_identifiers():
    g = np.random.default_rng(4)
    df = pd.DataFrame(g.normal(size=(500, 6)), columns=list('abcdef'))   # every value distinct, unordered
    assert _finding(_audit(df, split=Split('iid')), 'integrity', 'identifier_like') is None


# ---------------------------------------------------------------- sensitivity review routing (F4)

CFG = Sensitivity()


@pytest.mark.parametrize('lo, hi, overlap, flag, reasons', [
    (0.55, 0.90, 0.38, False, {'magnitude_spread', 'metric_dependent_neighbourhoods'}),   # strong visible signal
    (-0.08, 0.077, 0.38, False, {'no_setting_shows_contrast', 'metric_dependent_neighbourhoods'}),   # no signal
    (-0.003, 0.14, 0.38, True, {'contrast_setting_dependent', 'metric_dependent_neighbourhoods'}),
    (-0.30, 0.40, 0.90, True, {'contrast_setting_dependent', 'direction_change'}),
    (0.30, 0.35, 0.90, False, set()),
])
def test_review_routing_with_a_target(lo, hi, overlap, flag, reasons):
    from caramelab.lens.sensitivity import route_review

    got_flag, review, notes = route_review(lo, hi, overlap, CFG)
    assert got_flag is flag
    assert set(review) | set(notes) == reasons
    assert bool(review) is flag


def test_review_routing_without_a_target():
    from caramelab.lens.sensitivity import route_review

    assert route_review(None, None, 0.38, CFG)[0] is True
    assert route_review(None, None, 0.90, CFG) == (False, [], [])


def test_strong_visible_signal_is_not_flagged_for_review():
    g = np.random.default_rng(11)
    n = 1200
    latent = g.normal(size=n)
    views = latent[:, None] + 0.3 * g.normal(size=(n, 16))
    df = pd.DataFrame(np.hstack([views, g.normal(size=(n, 112))]), columns=[f'f{i}' for i in range(128)])
    df['y'] = latent + 0.2 * g.normal(size=n)
    r = _audit(df, target='y', task='regression', split=Split('iid'), sensitivity=Sensitivity())
    f = _finding(r, 'sensitivity', 'matched_grid')
    assert f.metrics['min_eval_gain'] > 0.3
    assert f.metrics['review_flag'] is False and f.priority == 'info'
    assert 'magnitude_spread' in f.metrics['review_notes'] or f.metrics['eval_gain_span'] < CFG.contrast_spread_review
