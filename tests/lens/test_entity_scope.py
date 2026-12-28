"""Entity learning scope on synthetic data with known truth, and modular execution."""
import warnings

import numpy as np
import pandas as pd
import pytest

from caramelab.lens import EntityScope, audit
from caramelab.lens.modules import MODULES, plan


def _entities(kind, seed=0, E=80, n=40, p=6):
    g = np.random.default_rng(seed)
    e = np.repeat(np.arange(E), n)
    X = g.normal(size=(E * n, p))
    slope, level = np.ones(E), np.zeros(E)
    if kind == 'specific':                      # each entity responds to its own feature, with its own sign
        feat, slope = g.integers(0, p, E), g.choice([-1.5, 1.5], E)
        y = slope[e] * X[np.arange(E * n), feat[e]]
    else:
        if kind == 'intercept':
            level = 2 * g.normal(size=E)
        y = slope[e] * X[:, 0] + level[e]
    df = pd.DataFrame(X, columns=[f'x{i}' for i in range(p)])
    df['site'] = e
    df['y'] = y + 0.3 * g.normal(size=E * n)
    return df


def _scope(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return audit(df, target='y', task='regression', roles={'entity': 'site'}, modules=['entity_scope'], **kw)


def _category(report, regime='known'):
    t = report.tables['entity_scope_synthesis']
    return t[t.regime.str.startswith(regime)].evidence_category.iloc[0]


@pytest.mark.parametrize('kind, expected', [
    ('shared', 'shared'),
    ('intercept', 'shared_heterogeneous'),
    ('specific', 'localized'),
])
def test_known_truths_are_recovered(kind, expected):
    assert _category(_scope(_entities(kind))) == expected


def test_entity_intercepts_leave_the_relationship_shared():
    t = _scope(_entities('intercept')).tables['entity_shared_structure'].set_index('quantity')
    assert t.loc['entity_level', 'ci_low'] > 0.5                   # entities differ strongly in level
    assert abs(t.loc['within_minus_cross', 'entity_balanced_mean']) < 0.05   # slope shared


def test_simpson_reversal_is_reported():
    g = np.random.default_rng(1)
    e = np.repeat(np.arange(80), 40)
    lev = 3 * g.normal(size=80)
    x = lev[e] + g.normal(size=e.size)
    df = pd.DataFrame({'x': x, 'z': g.normal(size=e.size), 'site': e,
                       'y': -2 * lev[e] + (x - lev[e]) + 0.3 * g.normal(size=e.size)})
    rel = _scope(df).tables['entity_relationships'].set_index('feature')
    assert rel.loc['x', 'simpson_reversal'] and not rel.loc['z', 'simpson_reversal']


def test_entity_proxy_feature_is_flagged_not_removed():
    df = _entities('shared')
    df['site_code'] = df.site * 1.0 + 1e-6 * np.random.default_rng(2).normal(size=len(df))
    r = _scope(df)
    f = next(f for f in r.findings if f.code == 'heterogeneity')
    assert 'site_code' in f.metrics['entity_proxy_features']
    assert 'site_code' in r.tables['entity_heterogeneity'].variable.tolist()


def test_too_few_entities_is_reported_as_insufficient():
    r = _scope(_entities('shared', E=12))
    assert _category(r) == 'insufficient'


def test_queries_never_see_later_rows_in_time_ordered_deployments():
    df = _entities('shared', E=40)
    df['when'] = pd.Timestamp('2024-01-01') + pd.to_timedelta(np.tile(np.arange(40), 40), unit='D')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = audit(df, target='y', task='regression', roles={'entity': 'site', 'time': 'when'},
                  deployment='known_entity_future', modules=['entity_scope'])
    f = next(f for f in r.findings if f.code == 'shared_structure')
    assert f.metrics['time_order_respected'] is True


def test_evaluation_targets_are_never_read():
    df = _entities('shared')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        base = audit(df, target='y', task='regression', roles={'entity': 'site'}, modules=['entity_scope'])
        ev = base.tables['split_positions'].query("split == 'evaluation'").row_position.to_numpy()
        changed = df.copy()
        changed.loc[ev, 'y'] = 1e6                                   # corrupt every evaluation target
        again = audit(changed, target='y', task='regression', roles={'entity': 'site'}, modules=['entity_scope'])
    for name in ('entity_shared_structure', 'entity_relationships', 'entity_scope_synthesis'):
        pd.testing.assert_frame_equal(base.tables[name], again.tables[name])


def test_scope_settings_are_validated():
    with pytest.raises(ValueError):
        EntityScope(neighbors=9, min_rows=5)


# ------------------------------------------------------------------ modular execution

def test_plan_adds_prerequisites_in_order():
    requested, executed = plan(['ambiguity'])
    assert requested == ('ambiguity',) and executed == ('integrity', 'geometry', 'ambiguity')
    assert plan(None)[1] == tuple(MODULES)
    with pytest.raises(ValueError):
        plan(['nope'])


def test_modular_run_skips_unselected_modules_and_says_so():
    df = _entities('shared')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = audit(df, target='y', task='regression', modules=['stability'], ambiguity=None)
    engines = {f.engine for f in r.findings}
    assert 'stability' in engines and not engines & {'geometry', 'sufficiency', 'missingness', 'relevance'}
    cov = r.tables['module_coverage'].set_index('module').status
    assert cov['stability'] == 'requested' and cov['integrity'] == 'prerequisite'
    assert cov['geometry'].startswith('skipped') and r.metadata['report_mode'] == 'modular'


def test_selected_module_gives_the_same_numbers_as_a_comprehensive_run():
    df = _entities('shared')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        full = audit(df, target='y', task='regression', roles={'entity': 'site'})
        part = audit(df, target='y', task='regression', roles={'entity': 'site'}, modules=['stability', 'entity_scope'])
    for name in ('stability', 'relationship_shift', 'entity_shared_structure', 'entity_scope_synthesis'):
        pd.testing.assert_frame_equal(full.tables[name], part.tables[name])


def test_cold_start_does_not_call_entity_specific_structure_shared():
    # Regression: an absolute-gain rule called cold start 'shared' for fully entity-specific truth.
    for seed in range(3):
        r = _scope(_entities('specific', seed=seed), deployment='new_entity')
        assert _category(r, 'new') == 'localized'


def test_singleton_entities_do_not_make_every_feature_a_proxy():
    g = np.random.default_rng(5)
    df = pd.DataFrame(g.normal(size=(600, 4)), columns=list('abcd'))
    df['site'] = np.arange(600)
    df['y'] = df.a + g.normal(size=600)
    r = _scope(df)
    het = next(f for f in r.findings if f.code == 'heterogeneity') if any(
        f.code == 'heterogeneity' for f in r.findings) else None
    assert het is None or het.metrics['entity_proxy_features'] == []


def test_categorical_relationship_is_examined_by_level():
    # Regression: a categorical feature crashed the relationship channel (read-only level indicator).
    g = np.random.default_rng(3)
    E, n = 60, 30
    lev = g.integers(0, 3, E * n)
    df = pd.DataFrame({"colour": np.array(["red", "green", "blue"])[lev], "x1": g.normal(size=E * n)})
    df["site"] = np.repeat(np.arange(E), n)
    df["y"] = np.array([-1.5, 0.0, 1.5])[lev] + 0.5 * g.normal(size=E * n)
    r = _scope(df)
    rel = r.tables["entity_relationships"]
    top = rel.iloc[0]
    assert top.term == "level" and top.source_column == "colour" and top.state == "consistent"
    assert _category(r) == "shared"


def test_conflicting_directions_are_kept_when_they_persist_on_discovery_rows():
    # Regression (opposite slopes): the conflict was discarded as 'not verified' because verification
    # asked for a consistent direction; a conflict is verified by persisting on discovery rows.
    g = np.random.default_rng(10_009)
    E, n = 96, 30
    e = np.repeat(np.arange(E), n)
    X = g.normal(size=(E * n, 4))
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    df["site"] = e
    df["y"] = 2 * np.where(e % 2 == 0, 1, -1) * X[:, 0] + 0.3 * g.normal(size=E * n)
    r = _scope(df, deployment="new_entity")
    top = r.tables["entity_relationships"].iloc[0]
    assert top.state == "conflicting" and bool(top.verified)
    assert _category(r) == "localized"


def test_weak_mixed_sign_term_is_not_a_consistent_relationship():
    # Regression (multiclass prior only): a term with 67% same sign and an unverifiable discovery
    # check was read as a shared direction.
    g = np.random.default_rng(10_007)
    E, n = 96, 30
    e = np.repeat(np.arange(E), n)
    df = pd.DataFrame(g.normal(size=(E * n, 4)), columns=[f"x{i}" for i in range(4)])
    dominant = g.integers(0, 3, E)[e]
    other = g.integers(0, 3, E * n)
    df["y"] = np.where(g.random(E * n) < 0.85, dominant, other)
    df["site"] = e
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = audit(df, target="y", task="classification", roles={"entity": "site"}, deployment="new_entity",
                  modules=["entity_scope"])
    rel = r.tables["entity_relationships"]
    assert not ((rel.state == "consistent") & (rel.same_sign_fraction < 0.8)).any()
    assert _category(r) == "entity_level_only"
