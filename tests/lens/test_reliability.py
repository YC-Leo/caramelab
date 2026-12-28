"""Reliability: sampling basis, work budgets, temporal contracts, eligibility, seeds."""
import tracemalloc
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp

import caramelab
from caramelab import lens
from caramelab.lens import Budget, Split, Stability, audit
from caramelab.lens.inference import KS, TV, Gap, Sampling, max_t_family
from caramelab.lens.relevance import audit_relevance
from caramelab.lens.report import Report
from caramelab.lens.statistics import tv

LIGHT = dict(ambiguity=None, representation=None, sensitivity=None)


def _audit(df, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return audit(df, **{**LIGHT, **kw})


def _metric(report, code, key):
    return next(f for f in report.findings if f.code == code).metrics[key]


def _direct(df, a, c, sampling, target=None, task='unsupervised', **budget):
    r = Report('check', {})
    audit_relevance(r, df, [n for n in df if n != target], target, task, a, c, sampling, Stability(), Budget(**budget))
    return r


# ------------------------------------------------------------------ statistics used by the permutation yardstick

def test_permutation_statistics_match_their_definitions():
    g = np.random.default_rng(0)
    for _ in range(30):
        n = int(g.integers(40, 300))
        x = np.round(g.normal(size=n), int(g.integers(0, 3)))        # ties included
        m = g.random((4, n)) < 0.4
        assert np.allclose(KS(x)(m), [ks_2samp(x[r], x[~r]).statistic for r in m])
        codes = g.integers(0, int(g.integers(2, 9)), n)
        assert np.allclose(TV(codes)(m), [tv(codes[r], codes[~r]) for r in m])
        miss = g.random(n) < 0.3
        assert np.allclose(Gap(miss)(m), [abs(miss[~r].mean() - miss[r].mean()) for r in m])


def test_max_t_matches_its_definition_and_has_family_resolution():
    g = np.random.default_rng(3)
    for _ in range(100):
        B, q = int(g.integers(19, 150)), int(g.integers(1, 8))
        perms = g.normal(size=(B, q)) * g.uniform(.5, 2, q) + g.normal(size=q)
        obs = g.normal(size=q) * 2
        adj, _ = max_t_family(obs, perms, 0.05)
        S = np.vstack([obs, perms])
        Z = (S - S.mean(0)) / S.std(0)
        assert np.allclose(adj, [(Z.max(1) >= Z[0, j]).sum() / (B + 1) for j in range(q)])
    perms, obs = g.normal(size=(199, 200)), g.normal(size=200)
    obs[0] = 8
    adj, _ = max_t_family(obs, perms, 0.05)
    assert adj[0] == pytest.approx(1 / 200) and (adj[1:] > 0.05).all()   # one shifted cue among 200 is resolvable


# ------------------------------------------------------------------ the sampling basis of a bound

def test_clustered_null_without_declared_units_withholds_the_bound():
    g = np.random.default_rng(41)
    x = np.repeat(g.normal(size=12), 100)                      # 12 independent values, 100 copies each
    r = _direct(pd.DataFrame({'x': x}), np.arange(600), np.arange(900, 1200), Sampling('undeclared', None))
    t = r.tables['stability']
    assert t.shift_category.iloc[0] == 'bound_withheld' and not t.flag.any()


def test_clustered_null_with_too_few_entities_reports_unavailable():
    g = np.random.default_rng(41)
    x = np.repeat(g.normal(size=12), 100)
    units = np.repeat(np.arange(12), 100)
    r = _direct(pd.DataFrame({'x': x}), np.arange(600), np.arange(900, 1200), Sampling('entity_declared', units))
    m = next(f for f in r.findings if f.code == 'marginal_shift').metrics
    assert r.tables['stability'].shift_category.iloc[0] == 'bound_unavailable'
    assert m['sampling_status'] == 'unavailable' and 'too few independent units' in m['sampling_reason']


def test_entity_randomized_split_of_clustered_null_rarely_flags():
    flagged = 0
    for seed in range(20):
        g = np.random.default_rng(100 + seed)
        ent = np.repeat(np.arange(60), 20)
        df = pd.DataFrame({f'x{i}': np.repeat(g.normal(size=60), 20) + 0.3 * g.normal(size=1200) for i in range(8)})
        df['site'] = ent
        r = _audit(df, roles={'entity': 'site'}, budget=Budget(seed=seed))
        assert r.metadata['sampling_basis'] == 'entity_randomized'
        flagged += _metric(r, 'marginal_shift', 'flags') > 0
    assert flagged <= 3


def test_row_randomized_split_ignores_hidden_clusters_correctly():
    flagged = 0
    for seed in range(20):
        g = np.random.default_rng(200 + seed)
        df = pd.DataFrame({f'x{i}': np.repeat(g.normal(size=12), 100) for i in range(5)})
        r = _audit(df, split=Split('iid'), budget=Budget(seed=seed))
        assert r.metadata['sampling_basis'] == 'row_randomized'
        flagged += _metric(r, 'marginal_shift', 'flags') > 0
    assert flagged <= 3


# ------------------------------------------------------------------ work is bounded before allocation

def test_high_cardinality_categories_stay_within_the_memory_budget():
    n = 2000
    df = pd.DataFrame({'id': [f'a{i}' for i in range(n)], 'x': np.random.default_rng(1).normal(size=n)})
    tracemalloc.start()
    r = _direct(df, np.arange(1000), np.arange(1000, 2000), Sampling('row_randomized', np.arange(n)), max_working_mb=32)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 64 * 2**20
    assert r.tables['stability'].set_index('feature').loc['id', 'effect'] == pytest.approx(1.0)


def test_work_beyond_the_permutation_budget_is_reported_not_attempted():
    g = np.random.default_rng(2)
    df = pd.DataFrame(g.normal(size=(1000, 10)), columns=[f'x{i}' for i in range(10)])
    r = _direct(df, np.arange(500), np.arange(500, 1000), Sampling('row_randomized', np.arange(1000)),
                max_permutation_cells=1000)
    m = next(f for f in r.findings if f.code == 'marginal_shift').metrics
    assert m['sampling_status'] == 'unavailable' and 'work budget' in m['sampling_reason']


# ------------------------------------------------------------------ temporal deployment is explicit

def _timed(n=150, seed=9):
    g = np.random.default_rng(seed)
    return pd.DataFrame({'origin': pd.date_range('2024-01-01', periods=n), 'x': g.normal(size=n)})


def test_origin_only_requires_a_deployment():
    with pytest.raises(ValueError, match='deployment'):
        _audit(_timed(), roles={'origin': 'origin'})


def test_future_deployment_orders_partitions_by_origin():
    df = _timed()
    r = _audit(df, roles={'origin': 'origin'}, deployment='future')
    sp = r.tables['split_positions']
    span = {k: (df.origin.iloc[v.row_position].min(), df.origin.iloc[v.row_position].max())
            for k, v in sp.groupby('split')}
    assert span['reference'][1] < span['discovery'][0] <= span['discovery'][1] < span['evaluation'][0]
    assert _metric(r, 'deployment_contract', 'chronology_verified') is True


def test_descriptive_override_is_labelled():
    r = _audit(_timed(), roles={'origin': 'origin'}, deployment='descriptive')
    f = next(f for f in r.findings if f.code == 'deployment_contract')
    assert f.metrics['deployment'] == 'descriptive' and f.priority == 'warning'


def test_labels_available_after_the_evaluation_start_are_purged():
    df = _timed(200)
    df['label_time'] = df.origin + pd.Timedelta(days=30)        # every label arrives 30 days after its origin
    r = _audit(df, roles={'time': 'origin', 'target_available': 'label_time'}, deployment='future')
    m = next(f for f in r.findings if f.code == 'deployment_contract').metrics
    assert m['purged_reference_rows'] + m['purged_discovery_rows'] > 0
    start = df.origin.iloc[r.tables['split_positions'].query("split == 'evaluation'").row_position].min()
    ref = r.tables['split_positions'].query("split != 'evaluation'").row_position
    assert (df.label_time.iloc[ref] <= start).all()


def test_time_and_entity_without_deployment_is_refused():
    df = _timed()
    df['site'] = np.arange(150) % 5
    with pytest.raises(ValueError, match='known_entity_future'):
        _audit(df, roles={'time': 'origin', 'entity': 'site'})


# ------------------------------------------------------------------ unavailable is not within range

def test_undefined_bootstrap_bound_is_not_counted_as_within_range():
    g = np.random.default_rng(5)
    y = np.tile(np.r_[1, np.zeros(39, dtype=int)], 2)
    x = np.r_[y[:40] * 10, g.normal(size=40)]
    r = _direct(pd.DataFrame({'x': x, 'y': y}), np.arange(40), np.arange(40, 80),
                Sampling('row_randomized', np.arange(80)), 'y', 'classification')
    rs = r.tables['relationship_shift'].iloc[0]
    assert rs.effect_change < -0.9 and rs.change_category == 'bound_unavailable' and not rs.flag
    assert _metric(r, 'relationship_shift', 'threshold_met_unassessed') == 1


# ------------------------------------------------------------------ reference-only eligibility

def test_unused_rows_do_not_change_reference_relevance():
    a, c = np.arange(60), np.arange(60, 120)
    d = pd.DataFrame({'x': np.tile(['a', 'b'], 60), 'y': np.tile([0, 1], 60)})
    d2 = pd.concat([d, pd.DataFrame({'x': [f'extra{i}' for i in range(51)], 'y': 0})], ignore_index=True)
    out = []
    for q in (d, d2):
        r = _direct(q, a, c, Sampling('row_randomized', np.arange(len(q))), 'y', 'classification')
        out.append(r.tables['relevance'].iloc[0][['metric', 'effect']].tolist())
    assert out[0] == out[1] == ['Cramer_V', 1.0]


def test_novel_evaluation_levels_are_reported_separately():
    d = pd.DataFrame({'x': ['a', 'b'] * 50 + ['new'] * 50})
    r = _direct(d, np.arange(100), np.arange(100, 150), Sampling('row_randomized', np.arange(150)))
    assert r.tables['stability'].novel_level_rate.iloc[0] == 1.0


# ------------------------------------------------------------------ results do not depend on column order

def test_column_order_does_not_change_any_bound():
    g = np.random.default_rng(8)
    df = pd.DataFrame(g.normal(size=(300, 6)), columns=list('abcdef'))
    df['y'] = df.a + g.normal(size=300)
    df['k'] = g.choice(list('pqr'), 300)
    df.loc[200:, 'b'] += 2
    split = Split('iid')
    one = _audit(df, target='y', task='regression', split=split)
    two = _audit(df[['k', 'f', 'y', 'e', 'b', 'd', 'c', 'a']], target='y', task='regression', split=split)
    for name in ('stability', 'relationship_shift'):
        x = one.tables[name].set_index('feature').sort_index()
        z = two.tables[name].set_index('feature').sort_index()
        pd.testing.assert_frame_equal(x, z[x.columns])


# ------------------------------------------------------------------ independent versions

def test_lens_version_is_independent_of_the_host():
    r = _audit(pd.DataFrame({'x': np.arange(50.0)}), split=Split('iid'))
    assert lens.__version__ == '0.1.0'
    assert r.metadata['lens_version'] == '0.1.0'
    assert r.metadata['host_package'] == 'caramelab ' + caramelab.__version__
    assert r.metadata['schema_version'] == lens.SCHEMA_VERSION and r.metadata['rules_version']
