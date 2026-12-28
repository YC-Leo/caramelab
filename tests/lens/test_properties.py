"""Whole-audit properties: invariances the statistics promise, determinism, and no false structure without signal."""
import json
import warnings

import numpy as np
import pandas as pd
import pytest

from caramelab.lens import Budget, Split, audit

SMALL = Budget(reference=600, discovery=300, evaluation=300, saturation_reference=300, saturation_queries=150)
# Tables whose numbers must not depend on the units of the features or of a regression target.
UNIT_FREE = ['sensitivity_grid', 'ambiguity_rows', 'local_contrasts', 'relevance', 'nonlinear_marginal',
             'interaction_discovery', 'stability', 'spectrum', 'redundant_pairs', 'label_review']


def _frame(task, n=1200, seed=5):
    g = np.random.default_rng(seed)
    df = pd.DataFrame(g.normal(size=(n, 8)), columns=[f'x{i}' for i in range(8)])
    signal = df.x0 + df.x1 * df.x2
    df['y'] = signal + 0.5 * g.normal(size=n) if task == 'regression' else np.where(signal > 0, 'b', 'a')
    return df


def _run(df, task):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return audit(df, target='y', task=task, split=Split('iid'), budget=SMALL)


def _numbers(report, names):
    out = {}
    for n in names:
        t = report.tables.get(n)
        if t is not None:
            out[n] = t.select_dtypes('number').reset_index(drop=True)
    return out


def _same(a, b):
    assert a.keys() == b.keys() and a
    for n in a:
        pd.testing.assert_frame_equal(a[n], b[n], check_exact=False, rtol=1e-9, atol=1e-12, obj=n)


@pytest.mark.parametrize('task', ['regression', 'classification'])
def test_rescaling_features_changes_no_statistic(task):
    df = _frame(task)
    scaled = df.copy()
    feats = [c for c in df if c != 'y']
    scaled[feats] = scaled[feats] * 4.0                       # a power of two keeps z-scores exact
    _same(_numbers(_run(df, task), UNIT_FREE), _numbers(_run(scaled, task), UNIT_FREE))


def test_rescaling_a_regression_target_changes_no_statistic():
    df = _frame('regression')
    scaled = df.assign(y=df.y * 4.0)
    _same(_numbers(_run(df, 'regression'), UNIT_FREE), _numbers(_run(scaled, 'regression'), UNIT_FREE))


def test_renaming_classes_in_the_same_order_changes_only_the_names():
    df = _frame('classification')
    renamed = df.assign(y=df.y.map({'a': 'negative', 'b': 'positive'}))
    _same(_numbers(_run(df, 'classification'), UNIT_FREE), _numbers(_run(renamed, 'classification'), UNIT_FREE))


def test_the_same_input_gives_the_same_evidence(tmp_path):
    df = _frame('classification')
    docs = []
    for name in ('a', 'b'):
        _run(df, 'classification').to_bundle(tmp_path / name)
        d = json.loads((tmp_path / name / 'evidence.json').read_text())
        d['metadata'].pop('elapsed_seconds')
        docs.append(d)
    assert docs[0] == docs[1]


def test_no_signal_with_imbalanced_classes_shows_no_contrast():
    """With labels independent of the features, local neighbours disagree as often as random pairs."""
    g = np.random.default_rng(11)
    df = pd.DataFrame(g.normal(size=(1500, 6)), columns=[f'x{i}' for i in range(6)])
    df['y'] = np.where(g.random(1500) < 0.05, 'rare', 'common')
    grid = _run(df, 'classification').tables['sensitivity_grid']
    gains = grid.loc[grid.partition == 'evaluation', 'contrast_gain'].dropna()
    assert len(gains) and gains.abs().max() < 0.15


def test_a_strong_signal_shows_a_clear_contrast():
    """Every setting stays above the no-signal band (|gain| < 0.15), even with 6 of 8 features pure noise."""
    grid = _run(_frame('classification'), 'classification').tables['sensitivity_grid']
    gains = grid.loc[grid.partition == 'evaluation', 'contrast_gain'].dropna()
    assert gains.min() > 0.2
