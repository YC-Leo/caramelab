"""Notebooks: code written in cells is read from the text the notebook keeps, keys stay stable when a cell is run
again, code without source is opaque, and blueprints, comparisons and graphs display inline."""


import json
import linecache
import subprocess
import sys
import textwrap

import pytest

from caramelab import dessertfab as fab

from . import cases, helpers

CELL = '''\
def cell_helper(x):
    """Cell helper."""
    return x + 1


def cell_pipeline(x):
    """Cell algorithm."""
    return cell_helper(x)


class CellModel:
    """A model written in a cell."""

    scale = 2

    def predict(self, x):
        """Predict in a cell."""
        return cell_helper(x)
'''


@pytest.fixture
def session():
    """Code run the way a notebook runs a cell: its source is in the line cache under a pseudo-filename, and its
    module has no file. Nothing here is a real notebook."""
    names = []

    def run(src, filename, module='nb_cell'):
        linecache.cache[filename] = (len(src), None, src.splitlines(True), filename)
        names.append(filename)
        ns = {'__name__': module}
        exec(compile(src, filename, 'exec'), ns)
        return ns
    yield run
    for n in names:
        linecache.cache.pop(n, None)


def test_a_cell_function_is_read_with_its_helpers(session):
    ns = session(CELL, '<ipython-input-1-aaaa>')
    d = helpers.doc(ns['cell_pipeline'])
    names = {c['name']: c for c in d['components']}
    assert set(names) == {'cell_pipeline', 'cell_helper'}
    assert helpers.calls(d, 'cell_pipeline') == {'cell_helper': 'inferred'}
    assert names['cell_pipeline']['key'] == 'nb_cell.cell_pipeline'          # no transient file name in the key
    assert names['cell_pipeline']['code']['path'] == '<cell>'
    assert names['cell_pipeline']['doc']['summary'] == 'Cell algorithm.'
    assert not d['coverage'].get('opaque') and not d['coverage'].get('not_followed')
    assert all(not c.get('stages') for c in d['components'])                  # no stage invented


def test_a_cell_class_and_its_methods_are_read(session):
    ns = session(CELL, '<ipython-input-2-bbbb>')
    d = helpers.doc(ns['CellModel']())
    root = d['components'][0]
    assert root['name'] == 'CellModel' and not root.get('opaque') and root['inventory'] == 'complete'
    assert root['code'] and root['code']['path'] == '<cell>' and root['doc']['summary'] == 'A model written in a cell.'
    assert helpers.calls(d, 'predict') == {'cell_helper': 'inferred'}
    pred = next(c for c in d['components'] if c['name'] == 'predict')
    assert pred['doc']['summary'] == 'Predict in a cell.' and pred['stages'] == ['inference']


def test_rerunning_a_cell_keeps_keys(session):
    a = helpers.doc(session(CELL, '<ipython-input-3-cccc>')['CellModel']())
    b = helpers.doc(session(CELL.replace('x + 1', 'x + 2'), '<ipython-input-4-dddd>')['CellModel']())
    c = fab.compare(a, b)
    s = c.summary()
    assert (s['added'], s['removed'], s['unknown'], s['implementation']) == (0, 0, 0, 1)
    assert [x['key'] for x in c.changes] == ['nb_cell.cell_helper']


def test_code_without_source_is_opaque_never_complete(session):
    ns = {'__name__': 'nb_exec'}
    exec(compile(CELL, '<string>', 'exec'), ns)                                 # no source anywhere
    d = helpers.doc(ns['cell_pipeline'])
    assert d['components'][0].get('opaque') is True and d['coverage']['opaque'] == 1
    d = helpers.doc(ns['CellModel']())
    assert d['components'][0]['inventory'] == 'opaque'
    caller = session('def uses(x):\n    return cell_helper(x)\n', '<ipython-input-5-eeee>', module='nb_exec')
    caller['cell_helper'] = ns['cell_helper']
    d = helpers.doc(caller['uses'])
    assert d['coverage']['not_followed'] + d['coverage']['unresolved_calls'] >= 1   # listed, not silently dropped
    assert any('source' in u for u in d['components'][0].get('unresolved') or ())


def test_real_ipython_cells(tmp_path):
    pytest.importorskip('IPython')
    script = textwrap.dedent('''
        import json, warnings
        warnings.simplefilter('ignore')
        from IPython.core.interactiveshell import InteractiveShell
        from caramelab import dessertfab as fab
        sh = InteractiveShell.instance()
        src = %r
        assert sh.run_cell(src, store_history=True, silent=True).success
        F = fab.blueprint(sh.user_ns['cell_pipeline'])
        M = fab.blueprint(sh.user_ns['CellModel']())
        assert sh.run_cell(src.replace('x + 1', 'x + 2'), store_history=True, silent=True).success
        M2 = fab.blueprint(sh.user_ns['CellModel']())
        g = fab.Graph('g'); g.connect(g.input('x'), g.step('y'))
        mime = {k: sorted(sh.display_formatter.format(o)[0]) for k, o in
                (('factory', F), ('comparison', fab.compare(M, M2)), ('graph', g))}
        d, m = F.to_contract(), M.to_contract()
        print(json.dumps(dict(
            fn=sorted(c['name'] for c in d['components']), fn_edges=len(d['edges']), fn_cov=d['coverage'],
            cls=sorted(c['name'] for c in m['components']), cls_opaque=m['components'][0].get('opaque'),
            cls_edges=len(m['edges']), rerun=fab.compare(M, M2).summary(), mime=mime)))
    ''') % CELL
    out = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True, timeout=300, cwd=tmp_path)
    assert out.returncode == 0, out.stderr[-2000:]
    r = json.loads(out.stdout.strip().splitlines()[-1])
    assert r['fn'] == ['cell_helper', 'cell_pipeline'] and r['fn_edges'] == 1
    assert r['cls'] == ['CellModel', 'cell_helper', 'predict'] and not r['cls_opaque'] and r['cls_edges'] >= 1
    assert (r['rerun']['added'], r['rerun']['removed'], r['rerun']['implementation']) == (0, 0, 1)
    assert all('text/html' in v for v in r['mime'].values()), r['mime']


def test_inline_display_for_comparisons_and_graphs():
    F = fab.blueprint(cases.managers.Flow())
    g = fab.Graph('g')
    g.connect(g.input('x'), g.step('y'))
    for obj in (F, fab.compare(F, F), g):
        h = obj._repr_html_()
        assert h.startswith('<iframe') and 'sandbox=' in h and 'srcdoc=' in h
        assert '<script' not in h                                              # the page is escaped inside srcdoc
