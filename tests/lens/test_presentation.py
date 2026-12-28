"""Presentation layer: sections, frames, figures, notebook display and comprehensive/modular HTML."""
import re
import subprocess
import sys
import warnings

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from caramelab.lens import audit


def _data(seed=0, E=40, n=25):
    g = np.random.default_rng(seed)
    e = np.repeat(np.arange(E), n)
    X = g.normal(size=(E * n, 5))
    d = pd.DataFrame(X, columns=[f'x{i}' for i in range(5)])
    d['site'] = e
    d['y'] = X[:, 0] + 0.5 * g.normal(size=E * n)
    return d


@pytest.fixture(scope='module')
def full():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return audit(_data(), target='y', task='regression', roles={'entity': 'site'})


@pytest.fixture(scope='module')
def modular():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return audit(_data(), target='y', task='regression', roles={'entity': 'site'}, modules=['entity_scope'])


def test_sections_cover_every_finding_and_table_once(full):
    secs = [full.section(n) for n in full.sections().section]
    ids = [i for s in secs for i in s.evidence_ids]
    tabs = [t for s in secs for t in s.table_names]
    assert sorted(ids) == sorted(full.findings_frame().evidence_id)
    assert sorted(tabs) == sorted(full.tables)
    assert 'other' not in set(full.sections().section)  # every engine and table is mapped to a module


def test_frames_are_copies_and_figures_are_unregistered(full):
    f = full.frame('entity_coverage')
    f.loc[:, 'rows'] = -1
    assert (full.tables['entity_coverage'].rows >= 0).all()
    import matplotlib.pyplot as plt
    before = plt.get_fignums()
    figs = full.section('entity_scope').figures()
    assert figs and all(isinstance(x, Figure) for x in figs.values())
    assert plt.get_fignums() == before
    with pytest.raises(KeyError):
        full.figure('no_such_table')
    with pytest.raises(KeyError):
        full.section('nope')


def test_notebook_and_export_show_the_same_findings(full, tmp_path):
    h = full.to_html(tmp_path / 'r.html').read_text()
    frag = full.section('entity_scope').to_html()
    for i in full.section('entity_scope').evidence_ids:
        summary = full.findings[int(i[1:]) - 1].summary
        esc = summary.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;').replace("'", '&#x27;')
        assert esc in h and esc in frag
    s1, s2 = full._repr_html_(), full._repr_html_()
    assert s1 == s2 and 'data:image' not in s1  # summary is cheap and deterministic on repeated display
    assert 'entity_scope' in repr(full)


def test_modular_report_shows_requested_modules_only(modular, full, tmp_path):
    h = modular.to_html(tmp_path / 'm.html').read_text()
    shown = set(re.findall(r'id="module-([a-z_]+)"', h))
    assert shown == {'run', 'entity_scope'}
    hc = modular.to_html(tmp_path / 'c.html', mode='comprehensive').read_text()
    assert {'integrity', 'geometry', 'entity_scope'} <= set(re.findall(r'id="module-([a-z_]+)"', hc))
    # Same numbers whether the module ran alone or in the full audit.
    pd.testing.assert_frame_equal(modular.frame('entity_shared_structure'), full.frame('entity_shared_structure'))
    with pytest.raises(ValueError):
        modular.to_html(tmp_path / 'x.html', mode='bogus')
    with pytest.raises(ValueError):
        modular.to_html(tmp_path / 'x.html', sections=['bogus'])


def test_show_falls_back_to_text_outside_notebooks(full, capsys):
    assert full.show() is None
    out = capsys.readouterr().out
    assert 'State:' in out and 'Sections:' in out


def test_large_feature_inventory_renders(tmp_path):
    g = np.random.default_rng(1)
    d = pd.DataFrame(g.normal(size=(300, 1200)), columns=[f'f{i}' for i in range(1200)])
    d['y'] = d.f0 + g.normal(size=300)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = audit(d, target='y', task='regression', modules=['relevance', 'stability'])
    h = r.to_html(tmp_path / 'big.html').read_text()
    assert len(h) < 8_000_000 and 'Showing 30 of' in h  # previews stay capped


def test_importing_lens_leaves_the_matplotlib_backend_alone():
    code = ("import matplotlib; matplotlib.use('pdf'); import caramelab.lens; "
            "import matplotlib.pyplot as plt; print(matplotlib.get_backend())")
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == 'pdf'


def test_cli_runs_a_modular_audit(tmp_path):
    from caramelab.lens.__main__ import main

    _data().to_csv(tmp_path / 'd.csv', index=False)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        assert main([str(tmp_path / 'd.csv'), '--target', 'y', '--task', 'regression', '--entity', 'site',
                     '--deployment', 'new_entity', '--modules', 'entity_scope', '--out', str(tmp_path / 'o')]) == 0
    h = (tmp_path / 'o' / 'report.html').read_text()
    assert set(re.findall(r'id="module-([a-z_]+)"', h)) == {'run', 'entity_scope'}


def test_budget_blocked_modules_are_not_reported_as_assessed():
    from caramelab.lens import Budget

    g = np.random.default_rng(2)
    d = pd.DataFrame(g.normal(size=(400, 40)), columns=[f'f{i}' for i in range(40)])
    d['y'] = d.f0 + g.normal(size=400)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        r = audit(d, target='y', task='regression', budget=Budget(max_features=20))
    cov = dict(zip(r.tables['module_coverage'].module, r.tables['module_coverage'].status))
    assert cov['geometry'].endswith('not assessed (see findings)')
    assert cov['stability'] == 'requested'
    msg = next(f for f in r.findings if f.engine == 'geometry' and f.code == 'budget').summary
    assert 'max_features' in msg and '40 features' in msg


def test_label_review_top_rows_with_row_ids_and_thumbnails():
    from sklearn.datasets import load_digits

    obj = load_digits()
    d = pd.DataFrame(obj.data, columns=[f"p{i}" for i in range(64)], index=[f"img{i}" for i in range(len(obj.data))])
    g = np.random.default_rng(0)
    bad = g.choice(len(d), 120, replace=False)
    y = obj.target.copy()
    y[bad] = (y[bad] + 1) % 10
    d["label"] = y
    r = audit(d, target="label", task="classification", modules=["label_integrity"], sensitivity=None)
    calls = []

    def thumb(row_id):
        calls.append(row_id)
        return obj.images[int(row_id[3:])]

    lr = r.label_review(10, thumbnail=thumb)
    assert list(lr.frame["rank"]) == list(range(1, 11)) and lr.frame.row_id.str.startswith("img").all()
    assert (lr.frame.margin.diff().dropna() <= 0).all()
    html_a, html_b = lr._repr_html_(), lr._repr_html_()
    assert html_a == html_b and len(calls) == 10  # redisplay does not call the callback again
    assert html_a.count("data:image/png;base64,") == 10
    by = r.frame("label_review_by_class")
    assert by.evaluated.sum() == len(r.frame("label_review")) and (by.reference_rows > 0).all()


def test_feature_budget_skips_are_not_reported_as_not_applicable():
    # Regression: modules blocked by Budget.max_features were listed as 'not applicable'.
    from caramelab.lens import Budget

    g = np.random.default_rng(4)
    d = pd.DataFrame(g.normal(size=(300, 40)), columns=[f"f{i}" for i in range(40)])
    d["site"] = np.repeat(np.arange(30), 10)
    d["label"] = g.integers(0, 3, 300)
    r = audit(d, target="label", task="classification", roles={"entity": "site"}, budget=Budget(max_features=20))
    cov = dict(zip(r.frame("module_coverage").module, r.frame("module_coverage").status))
    for m in ("geometry", "ambiguity", "label_integrity", "entity_scope"):
        assert cov[m].startswith("requested") and "not assessed" in cov[m], (m, cov[m])
