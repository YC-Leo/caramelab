"""The review plan raises issues for entity scope, the temporal contract, cold start and unassessed shift."""
import warnings

import numpy as np
import pandas as pd

from caramelab.lens import Budget, audit
from .test_entity_scope import _entities


def _run(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return audit(df, **kw)


def _issues(r):
    return {x['id']: x for x in r.assess()['issues']}


def test_entity_specific_structure_is_review_first_for_its_deployment():
    r = _run(_entities('specific'), target='y', task='regression', roles={'entity': 'site'}, deployment='new_entity',
             modules=['entity_scope'])
    x = _issues(r)['entity_scope']
    assert x['priority'] == 'review_first' and 'new entities' in x['observation']


def test_forecasting_contract_is_in_the_plan():
    g = np.random.default_rng(0)
    y = np.cumsum(g.normal(size=1500))
    df = pd.DataFrame({'x': g.normal(size=1500), 'y': y, 't': pd.date_range('2021-01-01', periods=1500, freq='h')})
    r = _run(df, target='y', task='forecasting', roles={'time': 't'}, deployment='future', modules=['temporal'])
    assert 'forecast_contract' in _issues(r)


def test_cold_start_dominated_interactions_are_review_first():
    g = np.random.default_rng(1)
    n = 4000
    t = pd.date_range('2020-01-01', periods=n, freq='h')
    user = np.arange(n) // 5  # each user is active briefly, so later interactions come from new users
    df = pd.DataFrame({'u': user, 'i': g.integers(0, 200, n), 'r': g.integers(1, 6, n), 't': t})
    r = _run(df, target='r', task='recommendation', roles={'user': 'u', 'item': 'i', 'time': 't'})
    x = _issues(r)['cold_start']
    assert x['priority'] == 'review_first'
    assert r.assess()['state'] == 'review_priority_findings'


def test_large_shift_without_a_range_is_a_limitation_not_silence():
    g = np.random.default_rng(2)
    df = pd.DataFrame(g.normal(size=(3000, 3)), columns=list('abc'))
    df.loc[2000:, 'a'] += 2.0
    df['t'] = pd.date_range('2020-01-01', periods=3000, freq='h')
    r = _run(df, roles={'time': 't'}, deployment='future', modules=['stability'],
             budget=Budget(max_permutation_cells=1000))
    x = _issues(r)['shift_unassessed']
    assert x['priority'] == 'limitation' and 'max_permutation_cells' in x['observation']
