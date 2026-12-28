"""The inference design keeps every declared role, is judged on the assigned rows only,
never shuffles rows across a nested unit, does not treat a missing ID as an independent unit, and counts the distinct
value arrangements a null can produce. Unsupported designs abstain: the effect stays, the p-value and decision do not."""
import warnings

import numpy as np
import pandas as pd
import pytest

from caramelab import lens
from caramelab.lens.inference import inference_design, null_donors


def _audit(d, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return lens.audit(d, **kw)


def _finding(r, code):
    return next(f for f in r.findings if f.code == code)


def _assert_abstains(f):
    """Withheld inference: the gain and the reason are kept; no p-value, decision or inferential wording."""
    m = f.metrics
    assert m['inference_withheld'] is True and np.isfinite(m['heldout_gain'])
    assert m['heldout_permutation_p'] is None and m['restores_beyond_null'] is None
    assert m['null_basis'].startswith('withheld: ')
    assert 'p = ' not in f.summary and 'beyond its permutation null' not in f.summary


def _rows(seed, n=600):
    g = np.random.default_rng(seed)
    x, h = g.normal(size=n), g.normal(size=n)
    d = pd.DataFrame({'x': x, 'z': g.normal(size=n), 'y': x + 2 * h + g.normal(size=n)})
    return d, pd.DataFrame({'h': h})


# ------------------------------------------------------------------- descriptive deployment keeps its roles
@pytest.mark.parametrize('role', ['time', 'origin', 'entity', 'source'])
def test_descriptive_deployment_withholds_inference_for_every_dependence_role(role):
    d, c = _rows(34)
    d['k'] = pd.date_range('2020-01-01', periods=len(d)) if role in ('time', 'origin') else np.repeat(np.arange(60), 10)
    r = _audit(d, target='y', task='regression', roles={role: 'k'}, deployment='descriptive', candidate_features=c,
               modules=['candidates', 'stability'], sensitivity=None)
    assert r.metadata['inference_design']['withheld'].startswith('descriptive deployment')
    _assert_abstains(_finding(r, 'restoration'))
    shift = _finding(r, 'relationship_shift').metrics
    assert shift['bound_withheld_reason'] and shift['category_counts']['within_bound'] == 0
    assert shift['category_counts']['beyond_bound'] == 0


def test_descriptive_deployment_without_roles_keeps_row_inference():
    d, c = _rows(34)
    r = _audit(d, target='y', task='regression', deployment='descriptive', candidate_features=c,
               modules=['candidates'], sensitivity=None)
    m = _finding(r, 'restoration').metrics
    assert m['inference_withheld'] is False and m['heldout_permutation_p'] is not None


# --------------------------------------------------------- rows outside the partitions never change inference
def _nested_frame(seed=10, E=20, S=4, m=20):
    g = np.random.default_rng(seed)
    e, src = np.repeat(np.arange(E), S * m), np.repeat(np.arange(E * S), m)
    x, h = g.normal(size=(len(e), 2)), g.normal(size=len(e))
    d = pd.DataFrame({'e': e, 'src': src, 'x': x[:, 0], 'z': x[:, 1], 'y': x[:, 0] + 2 * h + g.normal(size=len(e))})
    return d, pd.DataFrame({'h': h})


def _explicit(d, c, split, **kw):
    r = _audit(d, target='y', task='regression', roles={'entity': 'e', 'source': 'src'}, deployment='new_entity',
               split=split, candidate_features=c, modules=['candidates'], sensitivity=None, **kw)
    return r, _finding(r, 'restoration').metrics


@pytest.mark.parametrize('extra', [
    {'e': 0, 'src': 4},          # a source that belongs to another entity: crossed, but only outside the partitions
    {'e': 0, 'src': np.nan},     # a missing source ID, outside the partitions
])
@pytest.mark.parametrize('where', ['end', 'start'])
def test_unassigned_rows_do_not_change_inference(extra, where):
    d, c = _nested_frame()
    base_split = lens.Split('group', np.arange(800), np.arange(800, 1200), np.arange(1200, 1600))
    _, base = _explicit(d, c, base_split)
    row = pd.DataFrame({'x': [0.0], 'z': [0.0], 'y': [0.0], **{k: [v] for k, v in extra.items()}})
    if where == 'end':
        d2, c2, shift = pd.concat([d, row], ignore_index=True), pd.concat([c, pd.DataFrame({'h': [0.0]})], ignore_index=True), 0
    else:
        d2, c2, shift = pd.concat([row, d], ignore_index=True), pd.concat([pd.DataFrame({'h': [0.0]}), c], ignore_index=True), 1
    split = lens.Split('group', np.arange(800) + shift, np.arange(800, 1200) + shift, np.arange(1200, 1600) + shift)
    r2, after = _explicit(d2, c2, split)
    keys = ('heldout_gain', 'heldout_permutation_p', 'restores_beyond_null', 'null_basis', 'inference_withheld')
    assert {k: after[k] for k in keys} == {k: base[k] for k in keys}
    assert r2.metadata['inference_design']['input_note']


def test_a_genuinely_crossed_assigned_row_withholds_inference():
    d, c = _nested_frame()
    d.loc[1200, 'src'] = 4  # an evaluation row of entity 15 now shares a source with entity 0
    split = lens.Split('group', np.arange(800), np.arange(800, 1200), np.arange(1200, 1600))
    r, _ = _explicit(d, c, split)
    assert 'crossed on the assigned rows' in r.metadata['inference_design']['withheld']
    _assert_abstains(_finding(r, 'restoration'))


# ----------------------------------------------------------- a nested unit is never broken by row shuffles
def _nested_design():
    e, src = np.repeat(np.arange(16), 10), np.repeat(np.arange(32), 5)  # 2 sources of 5 rows inside each entity
    df = pd.DataFrame({'e': e})
    return inference_design(df, 'e', src, None, False), e, src


@pytest.mark.parametrize('pattern, expected', [
    ('entity', 'whole entity groups swapped'),
    ('source', 'withheld: the value varies within entity groups but is constant within the nested source'),
    ('row', 'values permuted within each source group (nested in entity groups)'),
])
def test_nested_units_choose_a_null_that_keeps_both_units(pattern, expected):
    des, e, src = _nested_design()
    assert (des.unit, des.inner) == ('entity', 'source')
    key = {'entity': e, 'source': src, 'row': np.arange(len(e))}[pattern]
    donors, info = null_donors(des, np.arange(len(e)), np.zeros(len(e), int), key, 30, np.random.default_rng(0))
    assert info['null_basis'].startswith(expected)
    if donors is None:
        return
    for d in donors:  # every donor stays in the same source (row pattern) or moves whole entities (entity pattern)
        if pattern == 'row':
            assert (src[d] == src).all()
        else:
            moved = pd.DataFrame({'to': e, 'from': e[d]}).drop_duplicates()
            assert not moved['to'].duplicated().any()


def test_source_level_values_nested_in_entities_abstain():
    g = np.random.default_rng(938)
    E, S, m = 16, 5, 35
    e, src = np.repeat(np.arange(E), S * m), np.repeat(np.arange(E * S), m)
    h, b, x = g.normal(size=E * S), g.normal(size=E * S), g.normal(size=(len(e), 2))
    d = pd.DataFrame({'e': e, 'src': src, 'x': x[:, 0], 'z': x[:, 1], 'y': b[src] + g.normal(scale=.04, size=len(e))})
    r = _audit(d, target='y', task='regression', roles={'entity': 'e', 'source': 'src'}, deployment='new_entity',
               candidate_features=pd.DataFrame({'h': h[src]}), modules=['candidates'], sensitivity=None)
    _assert_abstains(_finding(r, 'restoration'))


# -------------------------------------------------------- a missing ID is not evidence of an independent unit
def _sourced(seed=77, fill=False):
    d, c = _rows(seed, 800)
    s = np.repeat(np.arange(200), 4).astype(float)
    s[:300] = np.nan
    if fill:
        s[:300] = 10_000 + np.arange(300)  # the user's explicit policy: each unknown row is its own source
    d['source'] = s
    return d, c


def test_missing_source_ids_withhold_and_are_counted_by_partition():
    d, c = _sourced()
    r = _audit(d, target='y', task='regression', roles={'source': 'source'}, candidate_features=c,
               modules=['candidates'], sensitivity=None)
    assert 'have no source ID' in r.metadata['inference_design']['withheld']
    contract = _finding(r, 'deployment_contract').metrics
    counts = contract['rows_missing_role_ids']['source']
    assert sum(counts.values()) == 300 and min(counts.values()) > 0
    assert any('not evidence of an independent source' in n for n in contract['notes'])
    assert r.tables['partition_contract'].rows_missing_source_id.sum() == 300
    _assert_abstains(_finding(r, 'restoration'))


def test_missing_source_ids_withhold_relationship_ranges_but_keep_stability_permutations():
    d, c = _sourced()
    r = _audit(d, target='y', task='regression', roles={'source': 'source'}, modules=['stability'], sensitivity=None)
    shift = _finding(r, 'relationship_shift').metrics
    assert shift['bound_withheld_reason'] == 'assigned rows with no source ID'
    assert shift['category_counts']['within_bound'] == shift['category_counts']['beyond_bound'] == 0
    assert r.metadata['sampling_basis'] == 'source_randomized'  # CarameLens's own assignment stays exact


def test_filling_missing_ids_with_unique_values_is_the_explicit_singleton_policy():
    d, c = _sourced(fill=True)
    r = _audit(d, target='y', task='regression', roles={'source': 'source'}, candidate_features=c,
               modules=['candidates'], sensitivity=None)
    m = _finding(r, 'restoration').metrics
    assert m['inference_withheld'] is False and m['heldout_permutation_p'] is not None


# -------------------------------------------- resolution counts distinct value arrangements, not labels
def test_resolution_counts_distinct_value_arrangements():
    des = inference_design(pd.DataFrame({'e': np.arange(7)}), 'e', None, None, False)
    key = np.array([0, 0, 0, 0, 0, 0, 1])
    donors, info = null_donors(des, np.arange(7), np.zeros(7, int), key, 49, np.random.default_rng(12))
    assert donors is None
    assert info['log10_labeled_permutations'] == pytest.approx(np.log10(5040))
    assert info['log10_distinct_assignments'] == pytest.approx(np.log10(7))


def test_distinct_values_keep_labeled_and_distinct_counts_equal():
    des = inference_design(pd.DataFrame({'e': np.arange(12)}), 'e', None, None, False)
    donors, info = null_donors(des, np.arange(12), np.zeros(12, int), np.arange(12), 5, np.random.default_rng(1))
    assert donors is not None and info['log10_distinct_assignments'] == pytest.approx(info['log10_labeled_permutations'])


# ----------------------------------------------- dependence declared under an explicit IID split (context paths)
def test_reference_replication_refuses_a_declared_source_under_explicit_iid_partitions():
    d, _ = _rows(5, 900)
    d['source'] = np.repeat(np.arange(300), 3)
    split = lens.Split('iid', np.arange(450), np.arange(450, 675), np.arange(675, 900))
    r = _audit(d, target='y', task='regression', roles={'source': 'source'}, split=split, modules=['ambiguity'],
               ambiguity=lens.Ambiguity(), sensitivity=None)
    f = _finding(r, 'reference_replication')
    assert f.status == 'not_applicable' and 'source' in f.summary
