"""Report scope: a modular report leads with what was asked, keeps skipped apart from unsupported, and the
capability matrix says which tasks are validated, coverage-only or only gated."""
import warnings

import numpy as np
import pandas as pd
import pytest

from caramelab import lens
from caramelab.lens import audit
from caramelab.lens import presentation as P


def _labels(seed=0, n=600):
    g = np.random.default_rng(seed)
    y = g.integers(0, 3, n)
    X = g.normal(size=(n, 6)) + y[:, None]
    d = pd.DataFrame(X, columns=[f'p{i}' for i in range(6)])
    d['const'] = 1.0  # gives the integrity prerequisite something to report
    flip = g.choice(n, 40, replace=False)
    y = y.copy()
    y[flip] = (y[flip] + 1) % 3
    d['label'] = y
    return d


@pytest.fixture(scope='module')
def label_only():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return audit(_labels(), target='label', task='classification', modules=['label_integrity'])


def test_modular_state_does_not_report_unrequested_target_diagnostics(label_only):
    a = label_only.assess()
    assert a['state'] != 'target_evidence_unavailable'
    # the comprehensive run of the same data does reach the target-contrast modules
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        full = audit(_labels(), target='label', task='classification')
    assert 'ambiguity' in full.metadata['modules_executed']


def test_modular_issues_lead_with_the_selected_module(label_only):
    issues = label_only.assess()['issues']
    scopes = [x['scope'] for x in issues]
    assert scopes[0] == 'selected' and 'prerequisite' in scopes
    assert scopes == sorted(scopes, key=lambda s: s != 'selected')
    assert issues[0]['id'].startswith('label')
    txt = P.text_summary(label_only)
    assert '[prerequisite module]' in txt
    assert txt.index('Review labels') < txt.index('[prerequisite module]')


def test_skipped_is_not_unsupported(label_only):
    cov = dict(zip(*label_only.frame('module_coverage')[['module', 'status']].T.values))
    assert cov['label_integrity'] == 'requested'
    assert cov['geometry'] == 'prerequisite'
    assert cov['relevance'] == 'skipped (not requested)'
    assert cov['interactions'] == 'not supported for this task'
    line = P.scope_line(label_only)
    assert 'Selected: label_integrity.' in line and 'not requested (not run, not passed)' in line
    assert 'Not supported for this task: interactions.' in line
    # the section listing names what ran; skipped modules are counted in the scope line, not listed
    listed = P.text_summary(label_only).split('Sections: ')[1]
    assert 'relevance' not in listed and 'label_integrity' in listed
    assert 'Selected: label_integrity.' in P.summary_body(label_only)


def test_comprehensive_runs_have_no_scope_line():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = audit(_labels(), target='label', task='classification')
    assert P.scope_line(r) == ''
    assert {x['scope'] for x in r.assess()['issues']} == {'selected'}


def test_capability_matrix_names_support_levels():
    m = lens.capabilities()
    level = dict(zip(m.task, m.support))
    assert {level[t] for t in ('regression', 'classification', 'unsupervised', 'forecasting')} == {'validated'}
    assert level['recommendation'] == level['ranking'] == 'coverage-only'
    assert {level[t] for t in ('multilabel', 'ordinal', 'survival', 'retrieval', 'anomaly')} == {'capability gate'}
    ranking = m.set_index('task').loc['ranking']
    assert 'query' in ranking.not_assessed and 'ranking quality' in ranking.not_assessed
    assert m.evidence.str.len().gt(0).all()


def test_repeated_display_does_not_recompute(label_only, monkeypatch):
    import caramelab.lens.core as core

    def boom(*a, **k):
        raise AssertionError('display recomputed the audit')

    for name in ('audit_geometry', 'audit_integrity', 'audit_ambiguity'):
        if hasattr(core, name):
            monkeypatch.setattr(core, name, boom)
    first, second = label_only._repr_html_(), label_only._repr_html_()
    assert first == second
    before = label_only.frame('label_review')
    label_only._repr_html_()
    pd.testing.assert_frame_equal(before, label_only.frame('label_review'))


def test_values_in_the_notebook_match_the_tables(label_only):
    """Exact parity: the counts shown are the stored finding metrics, with their denominator."""
    m = next(x for x in label_only.findings if x.engine == 'label_integrity').metrics
    shown = f"{m['positive_margin_rows']:,} of {m['evaluated']:,}"
    assert shown in label_only._repr_html_()
    assert (label_only.frame('label_review').margin > 0).sum() <= m['evaluated']


def test_fragment_fits_a_notebook_cell(label_only):
    h = label_only._repr_html_()
    assert 'max-width:1100px' in h and 'img{max-width:100%' in h and 'class="scroll"' in h
    assert '<script' not in h and 'http://' not in h and 'https://' not in h  # no external assets or analytics


def test_label_review_table_headers_match_cells_and_show_every_row(label_only):
    import re

    for thumb in (None, lambda rid: np.zeros((8, 8))):
        h = label_only.label_review(15, thumbnail=thumb).to_html()
        table = h[h.index('<table>'):h.index('</table>')]
        heads = len(re.findall(r'<th>', table.split('</thead>')[0]))
        rows = table.split('<tbody>')[1].split('</tr>')[:-1]
        assert rows and all(r.count('<td') == heads for r in rows)
        assert len(rows) == len(label_only.label_review(15).frame)
        assert 'profile contrast' in table and 'max-height' not in h.split('<h3>By recorded class')[0].split('</style>')[-1]
