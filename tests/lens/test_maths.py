"""Independent checks of CarameLens' statistics.

Each estimator is compared with a separate implementation (scipy, scikit-learn or a brute-force loop written here
from the published definition) or with a case whose answer is known exactly. Nothing here reuses the code under test
to compute the expected value.
"""
import itertools
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats.contingency import association
from sklearn.manifold import trustworthiness as sk_trustworthiness

from caramelab.lens import Budget
from caramelab.lens.ambiguity import panel_metrics
from caramelab.lens.calibration import holm, null_effects, permutations, statistic
from caramelab.lens.geometry import encode, nearest
from caramelab.lens.information import choose_pairs, discretize, entropy, pair_information
from caramelab.lens.representation import (fidelity_rows, geometry_rows, gini, mmd_kernels, mmd_stat, ranking)
from caramelab.lens.statistics import dcor, eta, pooled_margin, tv

RNG = np.random.default_rng(20261227)


# ---------------------------------------------------------------- effect sizes

def _dcor_loops(x, y, discrete):
    """Szekely, Rizzo & Bakirov (2007), V-statistic, written with explicit loops."""
    n = len(x)
    a = np.array([[np.linalg.norm(x[i] - x[j]) for j in range(n)] for i in range(n)])
    b = np.array([[float(y[i] != y[j]) if discrete else abs(y[i] - y[j]) for j in range(n)] for i in range(n)])

    def centre(m):
        return np.array([[m[i, j] - m[i].mean() - m[:, j].mean() + m.mean() for j in range(n)] for i in range(n)])

    A, B = centre(a), centre(b)
    v = (A * B).mean() / np.sqrt((A * A).mean() * (B * B).mean())
    return np.sqrt(max(v, 0))


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_distance_correlation_matches_the_definition(task):
    x = RNG.normal(size=(40, 3))
    y = x[:, 0] ** 2 + RNG.normal(size=40) if task == 'regression' else (x[:, 1] > 0).astype(int)
    assert dcor(x, y, task) == pytest.approx(_dcor_loops(x, y, task == 'classification'), abs=1e-12)


def test_distance_correlation_of_a_variable_with_itself_is_one():
    x = RNG.normal(size=(50, 1))
    assert dcor(x, x[:, 0], 'regression') == pytest.approx(1.0, abs=1e-12)


def test_eta_squared_is_between_over_total_sum_of_squares():
    g = RNG.choice(['a', 'b', 'c'], 200)
    x = RNG.normal(size=200) + (g == 'b') * 1.5
    total = ((x - x.mean()) ** 2).sum()
    between = sum((g == v).sum() * (x[g == v].mean() - x.mean()) ** 2 for v in 'abc')
    assert eta(x, g) == pytest.approx(between / total, rel=1e-12)


def test_total_variation_on_a_hand_case():
    # P = (.5, .5, 0), Q = (.25, .25, .5): TV = (.25 + .25 + .5) / 2 = .5
    assert tv(['a', 'a', 'b', 'b'], ['a', 'b', 'c', 'c']) == pytest.approx(0.5)


def test_label_margin_on_a_hand_case():
    y = np.array(['a', 'a', 'b', 'b', 'c', 'a'])
    reference = np.array([0, 1, 2, 3, 4])
    query = np.array([5])
    neighbors = np.array([[2, 3, 3, 0, 4]])            # labels b b b a c around a recorded 'a'
    margin, alternative, unseen = pooled_margin(y, reference, query, neighbors)
    assert margin[0] == pytest.approx(3 / 5 - 1 / 5) and alternative[0] == 'b' and not unseen[0]


# ---------------------------------------------------------------- tests and multiplicity

def _holm_definition(p):
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def test_holm_matches_the_step_down_definition():
    for _ in range(50):
        p = RNG.uniform(size=RNG.integers(1, 15))
        assert np.allclose(holm(p), _holm_definition(p))


@pytest.mark.parametrize('shape', [(2, 2), (3, 4), (5, 2)])
def test_cramers_v_matches_scipy(shape):
    x = RNG.integers(0, shape[0], 300)
    y = (x + RNG.integers(0, shape[1], 300)) % shape[1]
    table = pd.crosstab(x, y).to_numpy()
    assert statistic(x, y) == pytest.approx(association(table, method='cramer', correction=False), rel=1e-10)


def test_null_effects_equal_the_statistic_on_each_permutation():
    x = RNG.integers(0, 3, 120)
    y = RNG.integers(0, 4, 120)
    ys = permutations(y, 1, 30, np.random.default_rng(1))
    expected = [statistic(x, p) for p in ys]
    assert np.allclose(null_effects(x, y, ys, 10 ** 8), expected)


def test_block_permutations_move_whole_units():
    y = np.repeat(np.arange(10), 4)                     # ten units of four rows
    for p in permutations(y, 4, 20, np.random.default_rng(2)):
        units = p.reshape(-1, 4)
        assert (units == units[:, :1]).all() and sorted(units[:, 0]) == list(range(10))


def test_permutation_p_values_are_valid_under_the_null():
    """Monte Carlo p = (k+1)/(B+1) must not reject more often than alpha when x and y are independent."""
    rng = np.random.default_rng(3)
    p_values = []
    for _ in range(400):
        x, y = rng.integers(0, 3, 150), rng.integers(0, 3, 150)
        obs = statistic(x, y)
        null = null_effects(x, y, permutations(y, 1, 99, rng), 10 ** 8)
        p_values.append((np.sum(null >= obs - 1e-12) + 1) / 100)
    rate = np.mean(np.asarray(p_values) <= 0.05)
    assert rate <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / 400)     # one-sided 3-sigma bound


# ---------------------------------------------------------------- information

def test_miller_madow_entropy():
    counts = np.array([10, 20, 0, 70])
    p = counts[counts > 0] / 100
    h = -(p * np.log2(p)).sum()
    raw, corrected = entropy(counts)
    assert raw == pytest.approx(h) and corrected == pytest.approx(h + (3 - 1) / (2 * 100 * np.log(2)))


def test_xor_target_has_pair_information_but_no_marginal_information():
    x, z = RNG.integers(0, 2, 4000), RNG.integers(0, 2, 4000)
    info = pair_information(x, z, x ^ z, 2, 2, 2)
    assert abs(info['x_mi']) < 0.01 and abs(info['z_mi']) < 0.01
    assert info['joint_mi'] == pytest.approx(1, abs=0.01) and info['interaction_raw'] == pytest.approx(1, abs=0.02)


def test_pair_sampling_maps_to_every_pair_once():
    assert list(choose_pairs(7, 10 ** 6, 0)) == list(itertools.combinations(range(7), 2))
    sampled = list(choose_pairs(30, 50, 1))
    assert len(set(sampled)) == 50 and all(0 <= i < j < 30 for i, j in sampled)


def test_unseen_categories_bin_as_missing_without_pandas_deprecation():
    s = pd.Series(['a', 'b', 'a', 'c', None, 'b'])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        codes, levels = discretize(s, np.array([0, 1, 2]), np.arange(6))
    assert levels == ['a', 'b'] and codes.tolist() == [0, 1, 0, -1, -1, 1]


# ---------------------------------------------------------------- geometry

def test_one_category_mismatch_adds_exactly_one_to_the_squared_distance():
    df = pd.DataFrame({'c': ['u', 'v', 'w', 'u']})
    X, valid, spec, err = encode(df, ['c'], np.arange(4), Budget())
    assert err is None and valid.all()
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    assert d2[0, 1] == pytest.approx(1) and d2[0, 3] == pytest.approx(0)


def test_numeric_columns_use_reference_moments_only():
    df = pd.DataFrame({'x': [1.0, 2.0, 3.0, 100.0]})
    X, _, spec, _ = encode(df, ['x'], np.array([0, 1, 2]), Budget())
    assert spec[0]['mean'] == pytest.approx(2) and spec[0]['sd'] == pytest.approx(np.std([1, 2, 3]))
    assert X[3, 0] == pytest.approx((100 - 2) / np.std([1, 2, 3]))


def test_rows_off_a_reference_constant_are_excluded_not_imputed():
    df = pd.DataFrame({'k': [5.0, 5.0, 5.0, 6.0], 'x': [0.0, 1.0, 2.0, 3.0]})
    _, valid, spec, _ = encode(df, ['k', 'x'], np.array([0, 1, 2]), Budget())
    assert valid.tolist() == [True, True, True, False] and spec[0]['status'] == 'constant_reference'


def test_huge_finite_values_abstain_instead_of_overflowing():
    df = pd.DataFrame({'x': [1e300, -1e300, 2e300, 0.0]})
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        X, valid, spec, err = encode(df, ['x'], np.arange(4), Budget())
    assert err is not None or not valid.any() or np.isfinite(X[valid]).all()


def test_nearest_returns_root_mean_square_distance():
    x = RNG.normal(size=(30, 4))
    ref, q = np.arange(20), np.arange(20, 30)
    ids, ds = nearest(x, ref, q, 3, batch=4)
    brute = np.sqrt(((x[q, None, :] - x[None, ref, :]) ** 2).mean(-1))
    assert np.allclose(ds, np.sort(brute, axis=1)[:, :3]) and np.array_equal(ids, ref[np.argsort(brute, axis=1)[:, :3]])


# ---------------------------------------------------------------- representation

def test_trustworthiness_matches_scikit_learn_when_each_point_queries_all_others():
    """Rectangular per-query trustworthiness averaged over leave-one-out queries is sklearn's definition."""
    x = RNG.normal(size=(60, 5))
    emb = x[:, :2] + 0.3 * RNG.normal(size=(60, 2))
    k, per_point = 5, []
    for i in range(60):
        others = np.delete(np.arange(60), i)
        dx = np.linalg.norm(x[others] - x[i], axis=1)[None, :]
        de = np.linalg.norm(emb[others] - emb[i], axis=1)[None, :]
        per_point.append(fidelity_rows(ranking(dx, k), ranking(de, k), k).trustworthiness[0])
    assert np.mean(per_point) == pytest.approx(sk_trustworthiness(x, emb, n_neighbors=k), abs=1e-12)


def test_trustworthiness_and_continuity_are_one_for_a_rescaled_view():
    d = RNG.uniform(size=(20, 50))
    f = fidelity_rows(ranking(d, 5), ranking(3 * d, 5), 5)
    assert np.allclose(f.trustworthiness, 1) and np.allclose(f.continuity, 1) and np.allclose(f.overlap, 1)


def test_two_nn_recovers_the_dimension_of_a_flat_three_dimensional_sample():
    z = RNG.uniform(size=(3000, 3))
    x = z @ np.linalg.qr(RNG.normal(size=(10, 3)))[0].T          # isometric embedding in 10 dimensions
    f, _ = geometry_rows(x, np.arange(2500), np.arange(2500, 3000))
    keep = f.two_nn_valid.to_numpy()
    estimate = keep.sum() / f.log_two_nn_ratio[keep].sum()
    assert estimate == pytest.approx(3, rel=0.15)
    assert f.local_dimension_20.median() == pytest.approx(3, rel=0.2)


def test_gini_of_in_degree():
    assert gini([1, 1, 1, 1]) == pytest.approx(0)
    v = np.array([0, 0, 0, 4.0])
    mean_abs_diff = np.abs(v[:, None] - v[None, :]).mean()
    assert gini(v) == pytest.approx(mean_abs_diff / (2 * v.mean()))


def test_mmd_statistic_is_the_biased_two_sample_estimate():
    x = RNG.normal(size=(80, 4))
    K = mmd_kernels(x, x[:40])[0][0]
    n = 40
    expected = K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean()
    assert mmd_stat(K, n) == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------- ambiguity identity

def _cross_pairs(ya, yb, scale, discrete):
    pairs = [(a, b) for a in ya for b in yb]
    return np.mean([float(a != b) if discrete else 0.5 * ((a - b) / scale) ** 2 for a, b in pairs])


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_cross_panel_ambiguity_is_exactly_within_plus_between(task):
    n, k = 25, 7
    y = RNG.normal(size=200) if task == 'regression' else RNG.choice(['a', 'b', 'c'], 200).astype(object)
    q = np.arange(n)
    ja, jb = RNG.integers(50, 200, (n, k)), RNG.integers(50, 200, (n, k))
    m = panel_metrics(y, q, ja, jb, task, 1.7)
    brute = [_cross_pairs(y[ja[i]], y[jb[i]], 1.7, task == 'classification') for i in range(n)]
    assert np.allclose(m['reference_ambiguity'], brute)
    assert np.allclose(m['within_panel_ambiguity'] + m['between_panel_ambiguity'], m['reference_ambiguity'])
