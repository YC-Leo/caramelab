"""Task adapters: interactions, forecasting and capability-gated tasks."""
import warnings

import numpy as np
import pandas as pd
import pytest

from caramelab.lens import audit
from caramelab.lens.adapters import ADAPTERS


def _run(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return audit(df, **kw)


def _interactions(n=3000, seed=0):
    g = np.random.default_rng(seed)
    users = g.integers(0, 200, n).astype(str)
    items = (g.zipf(1.6, n) % 500).astype(str)                 # popular items dominate
    return pd.DataFrame({'user': users, 'item': items, 'rating': g.integers(1, 6, n),
                         'when': pd.Timestamp('2024-01-01') + pd.to_timedelta(np.sort(g.integers(0, 365, n)), 'D')})


def test_recommendation_reports_coverage_and_cold_start_without_features():
    r = _run(_interactions(), target='rating', task='recommendation', roles={'user': 'user', 'item': 'item', 'time': 'when'},
             deployment='future')
    m = next(f for f in r.findings if f.code == 'coverage' and f.engine == 'interactions').metrics
    assert m['users'] == 200 and 0 < m['density'] < 1 and m['item_popularity_gini'] > 0.5
    regimes = r.tables['cold_start_regimes']
    shares = regimes.dropna(subset=['share_of_later_interactions']).share_of_later_interactions
    assert shares.sum() == pytest.approx(1.0)
    cov = r.tables['module_coverage'].set_index('module').status
    assert cov['geometry'] == 'not supported for this task' and cov['missingness'] == 'not applicable'


def test_recommendation_needs_user_and_item_roles():
    with pytest.raises(ValueError, match='user and item'):
        _run(_interactions(), target='rating', task='recommendation', roles={'user': 'user'})


def test_forecasting_adds_temporal_checks_and_needs_time():
    g = np.random.default_rng(1)
    d = pd.DataFrame({'day': pd.date_range('2022-01-01', periods=500), 'x': g.normal(size=500)})
    d['y'] = np.cumsum(g.normal(size=500)) + d.x
    r = _run(d, target='y', task='forecasting', roles={'time': 'day'}, ambiguity=None, representation=None)
    f = next(f for f in r.findings if f.engine == 'temporal')
    assert f.metrics['lag1_autocorrelation'] > 0.5 and r.metadata['deployment'] == 'future'
    with pytest.raises(ValueError, match='time or origin'):
        _run(d.drop(columns='day'), target='y', task='forecasting')


@pytest.mark.parametrize('task', ['multilabel', 'ordinal', 'survival', 'retrieval', 'anomaly'])
def test_gated_tasks_run_generic_checks_only_and_keep_the_target_out(task):
    g = np.random.default_rng(2)
    d = pd.DataFrame({'a': g.normal(size=300), 'b': g.normal(size=300), 'label': g.integers(0, 3, 300)})
    r = _run(d, target='label', task=task)
    assert r.metadata['features'] == 2
    cov = r.tables['module_coverage'].set_index('module').status
    assert cov['geometry'] == 'not supported for this task' and cov['integrity'] in ('requested', 'prerequisite')
    assert not {f.engine for f in r.findings} & {'geometry', 'sufficiency', 'relevance'}


def test_capability_matrix_covers_every_adapter():
    r = _run(pd.DataFrame({'a': np.arange(100.0)}))
    assert set(r.tables['capability_matrix'].task) == set(ADAPTERS)


def test_interaction_density_is_distinct_pair_occupancy():
    n = 200
    df = pd.DataFrame({"u": np.tile(["a", "b"], n // 2), "i": np.tile(["x", "y"], n // 2), "rating": np.tile([3, 5], n // 2)})
    r = audit(df, task="recommendation", target="rating", roles={"user": "u", "item": "i"})
    m = next(f for f in r.findings if f.engine == "interactions" and f.code == "coverage").metrics
    assert m["density"] == 0.5 and m["distinct_user_item_pairs"] == 2
    assert m["repeated_user_item_pairs"] == 198 and m["events_per_pair_mean"] == 100


def test_interaction_density_bounds_and_missing_keys():
    g = np.random.default_rng(5)
    for users, items, events in [(3, 4, 500), (50, 40, 30), (1, 1, 7)]:
        df = pd.DataFrame({"u": g.integers(0, users, events).astype(str), "i": g.integers(0, items, events).astype(str)})
        df.loc[df.index[:2], "u"] = None
        df["x"] = g.normal(size=events)
        r = audit(df, task="recommendation", roles={"user": "u", "item": "i"})
        m = next(f for f in r.findings if f.engine == "interactions" and f.code == "coverage").metrics
        assert 0 < m["density"] <= 1
        assert m["rows_missing_user_or_item"] == 2 and m["interactions"] == events - 2
