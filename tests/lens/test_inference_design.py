"""One inference design for every permutation null of a row-attached value (candidate values, context labels):
which rows are exchangeable, which rows may be drawn, and how p-values and decisions agree."""
import warnings

import numpy as np
import pandas as pd
import pytest

from caramelab import lens
from caramelab.lens.inference import inference_design, null_donors, permutation_p
from caramelab.lens.statistics import class_profile_contrast


def _audit(d, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return lens.audit(d, **kw)


def _restoration(r):
    return next(f for f in r.findings if f.code == 'restoration').metrics


# ------------------------------------------------------------------------------------------------ the design itself
def test_design_names_the_unit_from_the_roles():
    n = 12
    df = pd.DataFrame({'e': np.repeat([0, 1, 2], 4), 't': pd.date_range('2020', periods=n, freq='D')})
    nested = np.repeat(np.arange(6), 2)            # each source inside one entity
    crossed = np.tile(np.arange(4), 3)             # sources span entities
    assert inference_design(df, None, None, None, False).unit == 'row'
    assert inference_design(df, 'e', None, None, False).unit == 'entity'
    assert inference_design(df, None, nested, None, False).unit == 'source'
    assert inference_design(df, 'e', nested, None, False).unit == 'entity'
    assert inference_design(df, 'e', crossed, None, False).withheld.startswith('entity and source groups are crossed')
    serial = inference_design(df, None, None, 't', False)
    assert serial.unit is None and serial.order is not None and serial.withheld is None
    assert inference_design(df, 'e', None, None, True).withheld  # descriptive deployment with dependence roles


def test_null_draws_stay_inside_the_eligible_rows_partitions_and_groups():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'e': np.repeat(np.arange(30), 10)})
    des = inference_design(df, 'e', None, None, False)
    rows = np.arange(0, 300, 1)
    parts = np.where(np.isin(df.e.to_numpy()[rows], np.arange(15)), 0, 2)
    unit_value = rng.normal(size=30)
    key = pd.factorize(unit_value[df.e.to_numpy()[rows]])[0]   # constant within entity
    donors, info = null_donors(des, rows, parts, key, 20, rng)
    assert info['null_basis'].startswith('whole entity groups swapped')
    for d in donors:
        assert (parts[d] == parts).all()                       # never across partitions
        src = df.e.to_numpy()[rows[d]]
        assert pd.Series(src).groupby(df.e.to_numpy()[rows]).nunique().eq(1).all()   # whole groups move together
    varying = np.arange(len(rows))                             # varies within entity: within-group null
    donors, info = null_donors(des, rows, parts, varying, 5, rng)
    assert 'beyond entity membership' in info['null_basis']
    for d in donors:
        assert (df.e.to_numpy()[rows[d]] == df.e.to_numpy()[rows]).all()


def test_too_few_units_withhold_the_null():
    df = pd.DataFrame({'e': np.repeat(np.arange(5), 40)})
    des = inference_design(df, 'e', None, None, False)
    rows = np.arange(200)
    donors, info = null_donors(des, rows, np.zeros(200, int), df.e.to_numpy(), 10, np.random.default_rng(0))
    assert donors is None and info['null_basis'].startswith('withheld: too few entity groups')


def test_p_value_and_decision_agree_with_ties_counted_against_the_claim():
    t = permutation_p(0.5, [0.5] * 2 + [0.0] * 17)
    assert t['p'] == pytest.approx(3 / 20) and not t['beyond_null']
    t = permutation_p(0.5, [0.1] * 19)
    assert t['p'] == pytest.approx(1 / 20) and t['beyond_null'] and t['min_attainable_p'] == pytest.approx(1 / 20)
    assert not permutation_p(-0.1, [-1.0] * 19)['beyond_null']   # a negative effect is never a restoration
    assert permutation_p(0.3, [np.nan] * 19)['p'] == 1.0          # undefined draws count against the claim


# ----------------------------------------------------------------------------------------- candidate restoration
def _candidate_frame(seed=414, n=1200):
    g = np.random.default_rng(seed)
    x = g.normal(size=(n, 3))
    h = g.integers(0, 2, n)
    d = pd.DataFrame(x, columns=['x', 'z', 'w'])
    d['y'] = x[:, 0] + 2 * h + g.normal(size=n)
    return d, pd.DataFrame({'context': h.astype(float)})


def test_unused_rows_never_change_the_candidate_null():
    d, c = _candidate_frame()
    sp = lens.Split('iid', np.arange(600), np.arange(600, 900), np.arange(900, 1200))
    base = _restoration(_audit(d, target='y', task='regression', split=sp, candidate_features=c,
                               modules=['candidates'], sensitivity=None))
    g = np.random.default_rng(1)
    for extra in (np.full(4000, np.nan), np.full(4000, 1e5), g.normal(size=4000)):
        dd = pd.concat([d, pd.DataFrame(g.normal(size=(4000, 4)), columns=d.columns)], ignore_index=True)
        cc = pd.concat([c, pd.DataFrame({'context': extra})], ignore_index=True)
        m = _restoration(_audit(dd, target='y', task='regression', split=sp, candidate_features=cc,
                                modules=['candidates'], sensitivity=None))
        for k in ('heldout_gain', 'heldout_null_q95', 'heldout_permutation_p', 'restores_beyond_null'):
            assert m[k] == base[k], k
    assert base['restores_beyond_null'] and base['null_basis'] == 'rows permuted within each partition'


def _grouped(seed, E=12, n=100):
    g = np.random.default_rng(seed)
    e, t = np.repeat(np.arange(E), n), np.tile(np.arange(n), E)
    h, b = g.normal(size=E), g.normal(size=E)
    z = g.normal(size=(E * n, 2))
    d = pd.DataFrame({'x': z[:, 0], 'z': z[:, 1], 'e': e,
                      'time': pd.Timestamp('2020-01-01') + pd.to_timedelta(t, unit='D'),
                      'y': b[e] + g.normal(scale=0.04, size=E * n)})
    return d, pd.DataFrame({'group_candidate': h[e]})


def test_a_group_level_candidate_is_tested_by_swapping_whole_groups():
    d, c = _grouped(509)  # a seed where a row-level null would call this independent candidate beyond chance
    m = _restoration(_audit(d, target='y', task='regression', roles={'entity': 'e', 'time': 'time'},
                            deployment='known_entity_future', candidate_features=c, modules=['candidates'],
                            sensitivity=None))
    assert m['null_basis'].startswith('whole entity groups swapped')
    assert m['heldout_gain'] > 0.3 and not m['restores_beyond_null'] and m['heldout_permutation_p'] > 0.05


def test_crossed_or_scarce_units_leave_the_gain_descriptive():
    d, c = _grouped(3, E=5)
    m = _restoration(_audit(d, target='y', task='regression', roles={'entity': 'e', 'time': 'time'},
                            deployment='known_entity_future', candidate_features=c, modules=['candidates'],
                            sensitivity=None))
    assert m['inference_withheld'] and m['heldout_permutation_p'] is None and m['restores_beyond_null'] is None
    d, c = _grouped(4, E=20, n=40)
    d['src'] = np.tile(np.arange(10), len(d) // 10)  # sources span entities
    m = _restoration(_audit(d, target='y', task='regression', roles={'entity': 'e', 'time': 'time', 'source': 'src'},
                            deployment='known_entity_future', candidate_features=c, modules=['candidates'],
                            sensitivity=None))
    assert m['inference_withheld'] and 'crossed' in m['null_basis']


def test_candidate_origin_names_the_kind_of_restoration():
    g = np.random.default_rng(10)
    x = g.normal(size=(1800, 6))
    d = pd.DataFrame(x, columns=[f'x{i}' for i in range(6)])
    d['y'] = x[:, 0] ** 2 + g.normal(scale=0.01, size=1800)
    c = pd.DataFrame({'square': x[:, 0] ** 2})
    kw = dict(target='y', task='regression', candidate_features=c, modules=['candidates'], sensitivity=None)
    unknown = _audit(d, **kw)
    derived = _audit(d, candidate_origin={'square': 'derived'}, **kw)
    mu, md = _restoration(unknown), _restoration(derived)
    assert mu['restores_beyond_null'] and mu['restoration_kind'] == 'unknown'
    assert md['restoration_kind'] == 'derived'
    f = next(f for f in derived.findings if f.code == 'restoration')
    assert f.status == 'inconclusive' and 'adds no newly measured information' in f.summary
    with pytest.raises(ValueError, match='candidate_origin'):
        _audit(d, candidate_origin={'square': 'measured'}, **kw)


# --------------------------------------------------------------------------------------------------- source groups
def _sourced(seed=200, groups=16, m=100):
    g = np.random.default_rng(seed)
    src = np.repeat(np.arange(groups), m)
    grp, lev = g.integers(0, 2, groups), g.normal(size=groups)
    return pd.DataFrame({'source': src, 'market': np.where(grp[src], 'A', 'B'), 'x': g.normal(size=len(src)),
                         'y': lev[src] + g.normal(scale=0.05, size=len(src))})


def test_a_declared_source_makes_partitions_source_disjoint_and_withholds_row_nulls():
    d = _sourced()
    r = _audit(d, target='y', task='regression', roles={'source': 'source'}, modules=['ambiguity'], sensitivity=None)
    assert r.metadata['sampling_basis'] == 'source_randomized' and r.metadata['split_mode'] == 'source_group'
    contract = next(f.metrics for f in r.findings if f.code == 'deployment_contract')
    assert contract['evaluation_rows_sharing_reference_source'] == 0
    assert r.metadata['inference_design']['unit'] == 'source'
    ctx = r.tables.get('ambiguity_contexts', pd.DataFrame())
    assert not ctx.replication.astype(str).str.startswith('replicated').any() or ctx.null_basis.str.contains(
        'source').all()
    assert 'IID calibration conflicts' in next(
        f.summary for f in _audit(d, target='y', task='regression', roles={'source': 'source'},
                                  calibration=lens.Calibration(mode='iid', assume_exchangeable=True),
                                  modules=['calibration']).findings if f.engine == 'calibration')


def test_neighbour_table_counts_distinct_sources():
    g = np.random.default_rng(0)
    d = pd.DataFrame({'x': g.normal(size=900), 'y': g.integers(0, 2, 900), 'src': np.repeat(np.arange(90), 10)})
    r = _audit(d, target='y', task='classification', roles={'source': 'src'}, modules=['label_integrity'])
    t = r.frame('neighbour_independence')
    assert {'median_distinct_sources', 'min_distinct_sources', 'queries_below_half_k_sources'} <= set(t.columns)
    assert (t.median_distinct_sources <= t.neighbours_per_query).all()


def test_class_profile_leaves_out_the_query_source_and_copies():
    g = np.random.default_rng(5)
    X = g.normal(size=(200, 3))
    X[150] = X[10]                                             # an exact copy of a reference row
    y = g.integers(0, 3, 200)
    src = np.repeat(np.arange(40), 5)
    ref, q = np.arange(120), np.arange(120, 200)
    got, _ = class_profile_contrast(X, y, ref, q, src)
    for i, row in enumerate(q):
        keep = ref[(src[ref] != src[row]) & ~np.all(X[ref] == X[row], axis=1)]
        cls = np.unique(y[keep])
        dist = {c: np.linalg.norm(X[row] - X[keep[y[keep] == c]].mean(0)) for c in cls}
        if y[row] not in dist:
            assert np.isnan(got[i])
            continue
        other = min(v for c, v in dist.items() if c != y[row])
        assert got[i] == pytest.approx(dist[y[row]] - other)


def test_label_review_by_either_cue():
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    y = y.copy()
    idx = np.flatnonzero(y == 7)[:150]
    y[idx[:120]] = 1                                           # a systematic error repeated in a cluster
    d = pd.DataFrame(X, columns=[f'p{i}' for i in range(64)])
    d['label'] = y
    r = _audit(d, target='label', task='classification', modules=['label_integrity'])
    by_m, by_p, both = (r.label_review(20, by=b).frame for b in ('margin', 'profile', 'both'))
    assert (by_p.profile_contrast.diff().dropna() <= 0).all() and (by_m.margin.diff().dropna() <= 0).all()
    assert ((both.margin > 0) & (both.profile_contrast > 0)).all()
    cues = r.frame('label_review_cues')
    assert cues.rows.sum() == cues.evaluated.iloc[0] == len(r.frame('label_review'))
    assert 'label_review_by_profile' in r.tables and 'Which cues flag a row' in r.label_review(5)._repr_html_()
    with pytest.raises(ValueError):
        r.label_review(5, by='composite')
