"""Comparing two blueprints: added, removed, moved, retyped, rewired and edited parts with stable keys; what each
side could not read is unknown, never removed; the comparison states its limits."""


import copy
import importlib.util
import json
import os
import subprocess
import sys
import textwrap

import pytest
from sklearn.linear_model import Lasso, Ridge
from sklearn.pipeline import Pipeline

from caramelab import dessertfab as fab

from . import cases, helpers

BASE = '''
import numpy as np


def clean(X):
    """Fill missing values with zeros."""
    return np.nan_to_num(X)


def boost(Z):
    """Scale the features up."""
    return Z * 2.0


class Scaler:
    """Centre the columns."""

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        return self

    def transform(self, X):
        return X - self.mean_


class Algo:
    """A toy algorithm."""

    def __init__(self, alpha=1.0, use_boost=True):
        self.alpha = alpha
        self.use_boost = use_boost
        self.scaler = Scaler()

    def fit(self, X, y):
        """Learn."""
        Z = self._prep(X, fit=True)
        self.coef_ = np.linalg.lstsq(Z, y, rcond=None)[0]
        return self

    def predict(self, X):
        """Predict."""
        Z = self._prep(X)
        if self.use_boost:
            Z = boost(Z)
        return Z @ self.coef_

    def _prep(self, X, fit=False):
        C = clean(X)
        if fit:
            self.scaler.fit(C)
        return self.scaler.transform(C)


def build():
    return Algo()
'''


@pytest.fixture
def base(tmp_path):
    return helpers.snapshot(tmp_path, 'base0', BASE)


def _edit(src, a, b):
    assert src.count(a) == 1, a
    return src.replace(a, b)


def _changes(c):
    """{(short key, kind)} of a comparison, ignoring unchanged components."""
    out = set()
    for x in c.changes:
        k = x['key'].rsplit('/', 1)[-1]
        owner, _, m = k.partition('#')
        if '/' not in x['key']:
            owner = owner.rsplit('.', 1)[-1]
        out.add((owner + ('#' + m if m else ''), x['change']))
    return out


def _kinds(cmp):
    return {(x['key'].rsplit('/', 1)[-1].rsplit('.', 1)[-1], x['change']) for x in cmp.changes}


def _port_graph(port):
    g = fab.Graph('port change')
    x = g.input('X')
    y = g.step('model', inputs={port: x})
    g.output('out', inputs=y)
    return g


_MODS = {}


def _module(name, src):
    """Import `src` as a module from a real file (so its source can be read)."""
    if name in _MODS:
        return _MODS[name]
    import tempfile
    folder = tempfile.mkdtemp(prefix='dfab_r5_')
    path = os.path.join(folder, name + '.py')
    with open(path, 'w') as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    _MODS[name] = m
    return m


CONSTANT_SOURCE = '''
FACTOR = 2
def helper(x):
    return x * FACTOR
class Model:
    """Simple scaler."""
    def predict(self, x):
        """Scale."""
        return helper(x)
def build():
    return Model()
'''


def _ports(evidence):
    g = fab.Graph('mixed')
    x, y = g.input('x'), g.step('y')
    g.connect(x, y)
    g.connect(x, y, port='value')
    d = g.to_contract()
    d['meta']['mode'] = 'structure'
    for e in d['edges']:
        e.update(source='source', evidence=evidence, evidence_counts={evidence: 1}, immediate=None)
    assert fab.validate(d) == []
    return d


def _rooms():
    g = fab.Graph('rooms')
    a, b = g.subgraph('a'), g.subgraph('b')
    a.step('leaf')
    b.step('other')
    d = g.to_contract()
    for c in d['components']:
        c['identity'] = c['name']
    return d


def _link():
    g = fab.Graph('loop')
    x, y = g.input('x'), g.step('y')
    g.connect(x, y)
    return g.to_contract()


def _plain():
    return helpers.doc(cases.partial.TrainOnly())


def _graph(label='features'):
    g = fab.Graph('q')
    a, b = g.input('x'), g.step('y')
    g.connect(a, b, label=label)
    return g.to_contract()


REVISIONS = [
    'def helper(x):\n    return x + 1\n\n\ndef component(x):\n    return helper(x)\n',
    'def helper(x):\n    return x + 1\n\n\ndef smooth(x):\n    return x / 2\n\n\n'
    'def component(x):\n    return smooth(helper(x))\n',
    'def helper(x):\n    return x + 1\n\n\ndef smooth(x):\n    return x / 2\n\n\n'
    'def component(x):\n    return smooth(helper(x))\n\n\nclass Full:\n    def fit(self, x):\n        return component(x)\n\n'
    '    def predict(self, x):\n        return component(x)\n',
]


def _rev(tmp_path, i, root):
    d = tmp_path / str(i)
    d.mkdir()
    (d / 'partial_model.py').write_text(REVISIONS[i])
    out = tmp_path / f'rev{i}.json'
    code = f'import partial_model as m; from caramelab import dessertfab as f; f.blueprint({root}).to_json({str(out)!r})'
    r = subprocess.run([sys.executable, '-c', code], cwd=d, capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, PYTHONHASHSEED=str(i)))
    assert r.returncode == 0, r.stderr
    return str(out)


def test_identical_revisions_compare_empty(tmp_path, base):
    again = helpers.snapshot(tmp_path, 'again1', BASE)
    c = fab.compare(base, again)
    assert c.changes == [] and c.unknown == []
    assert c.summary()['unchanged'] > 5


def test_reordering_the_source_is_not_a_change(tmp_path, base):
    moved = BASE.replace('def clean(X):', 'def _placeholder():\n    pass\n\n\ndef clean(X):')   # shifts every line
    moved = _edit(moved, '''    def _prep(self, X, fit=False):
        C = clean(X)
        if fit:
            self.scaler.fit(C)
        return self.scaler.transform(C)
''', '')
    moved = _edit(moved, '''    def fit(self, X, y):
        """Learn."""''', '''    def _prep(self, X, fit=False):
        C = clean(X)
        if fit:
            self.scaler.fit(C)
        return self.scaler.transform(C)

    def fit(self, X, y):
        """Learn."""''')
    c = fab.compare(base, helpers.snapshot(tmp_path, 'moved1', moved))
    assert c.changes == []


def test_an_inserted_helper_is_added_and_its_caller_rewired(tmp_path, base):
    new = _edit(BASE, '''def boost(Z):''', '''def smooth(Z):
    """Average neighbouring rows."""
    return Z


def boost(Z):''')
    new = _edit(new, '''        Z = self._prep(X)
        if self.use_boost:''', '''        Z = smooth(self._prep(X))
        if self.use_boost:''')
    c = fab.compare(base, helpers.snapshot(tmp_path, 'inserted1', new))
    assert _changes(c) == {('smooth', 'added'), ('Algo#predict', 'implementation'), ('Algo#predict', 'rewired'),
                           ('Algo#_prep', 'rewired'), ('boost', 'rewired')}
    back = fab.compare(c.after, c.before)                                   # reversing swaps added and removed
    assert ('smooth', 'removed') in _changes(back) and ('smooth', 'added') not in _changes(back)


def test_a_coefficient_change_is_an_implementation_change_only(tmp_path, base):
    c = fab.compare(base, helpers.snapshot(tmp_path, 'coef1', _edit(BASE, 'return Z * 2.0', 'return Z * 3.0')))
    assert _changes(c) == {('boost', 'implementation')}


def test_a_settings_change_is_a_settings_change_only(tmp_path, base):
    c = fab.compare(base, helpers.snapshot(tmp_path, 'cfg1', _edit(BASE, 'return Algo()', 'return Algo(alpha=2.0)')))
    assert _changes(c) == {('Algo', 'settings')}
    detail = next(x for x in c.changes if x['change'] == 'settings')
    assert detail['before']['alpha'] == 1.0 and detail['after']['alpha'] == 2.0


def test_a_docstring_change_is_a_docs_change_only(tmp_path, base):
    c = fab.compare(base, helpers.snapshot(tmp_path, 'doc1', _edit(BASE, 'Fill missing values with zeros.',
                                                        'Replace NaN with zero.')))
    assert _changes(c) == {('clean', 'docs')}


def test_rewiring_a_call(tmp_path, base):
    new = _edit(BASE, '''        C = clean(X)
        if fit:''', '''        C = X
        if fit:''')
    new = _edit(new, '''        Z = self._prep(X)
        if self.use_boost:''', '''        Z = self._prep(clean(X))
        if self.use_boost:''')
    c = fab.compare(base, helpers.snapshot(tmp_path, 'rewire1', new))
    got = _changes(c)
    assert {('Algo#_prep', 'rewired'), ('Algo#predict', 'rewired'), ('clean', 'rewired'), ('clean', 'stage')} <= got
    assert not any(k == 'clean' and ch in ('added', 'removed') for k, ch in got)


def test_moving_a_helper_to_another_stage(tmp_path, base):
    new = _edit(BASE, '''        Z = self._prep(X)
        if self.use_boost:
            Z = boost(Z)
        return Z @ self.coef_''', '''        Z = self._prep(X)
        return Z @ self.coef_''')
    new = _edit(new, '''        Z = self._prep(X, fit=True)
        self.coef_''', '''        Z = boost(self._prep(X, fit=True))
        self.coef_''')
    c = fab.compare(base, helpers.snapshot(tmp_path, 'stage1', new))
    st = next(x for x in c.changes if x['change'] == 'stage' and x['key'].endswith('.boost'))
    assert st['before'] == ['inference'] and st['after'] == ['training']


def test_a_rename_is_not_guessed(tmp_path, base):
    new = BASE.replace('clean(', 'clean_input(')
    c = fab.compare(base, helpers.snapshot(tmp_path, 'rename1', new))
    got = _changes(c)
    assert ('clean', 'removed') in got and ('clean_input', 'added') in got
    assert any(set(p) == {'clean', 'clean_input'} or len(p) == 2 for p in c.possible_renames)


def test_a_helper_used_in_two_stages_keeps_both_links(tmp_path, base):
    d = json.load(open(base))
    key = {x['id']: x['key'] for x in d['components']}
    into_prep = {key[e['src']].rsplit('#', 1)[-1] for e in d['edges']
                 if e['kind'] == 'call' and key[e['dst']].endswith('#_prep')}
    assert into_prep == {'fit', 'predict'}


def test_a_shared_object_is_one_component(tmp_path, base):
    new = _edit(BASE, "        self.scaler = Scaler()\n", "        self.scaler = Scaler()\n        self.backup = self.scaler\n")
    c = fab.compare(base, helpers.snapshot(tmp_path, 'shared1', new))
    assert not any(k.startswith('backup') or ch == 'added' for k, ch in _changes(c))


def test_a_conditional_branch_turned_off_by_settings_is_not_a_removal(tmp_path, base):
    c = fab.compare(base, helpers.snapshot(tmp_path, 'off1', _edit(BASE, 'return Algo()', 'return Algo(use_boost=False)')))
    assert _changes(c) == {('Algo', 'settings')}               # the `if` is still in the source


def test_missing_source_makes_the_implementation_unknown(tmp_path, base):
    c = fab.compare(base, helpers.snapshot(tmp_path, 'nosrc1', BASE, delete_source=True))
    assert not any(ch in ('added', 'removed', 'implementation') for _, ch in _changes(c))
    assert c.unknown and all(u['reason'] for u in c.unknown)


def test_compare_works_from_saved_files_alone_and_is_deterministic(tmp_path, base):
    other = helpers.snapshot(tmp_path, 'coef2', _edit(BASE, 'return Z * 2.0', 'return Z * 3.0'))
    assert 'algo' not in sys.modules
    code = f'from caramelab import dessertfab as fab; print(fab.compare({base!r}, {other!r}).to_json())'
    runs = [subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300,
                           env=dict(os.environ, PYTHONHASHSEED=s)) for s in ('1', '2')]
    assert all(r.returncode == 0 for r in runs), runs[0].stderr
    assert runs[0].stdout == runs[1].stdout
    assert json.loads(runs[0].stdout)['changes']


def test_compare_accepts_factories_documents_and_graphs():
    g1, g2 = fab.Graph('a'), fab.Graph('a')
    for g in (g1, g2):
        x = g.input('x')
        g.step('model', role='model', inputs=x)
    g2.step('report', role='metric')
    assert {(x['key'], x['change']) for x in fab.compare(g1, g2).changes} == {('report', 'added')}
    assert fab.compare(g1.to_factory(), g2.to_contract()).changes


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_the_diff_page_highlights_changes(tmp_path, base):
    new = _edit(_edit(BASE, 'return Z * 2.0', 'return Z * 3.0'), 'return Algo()', 'return Algo(alpha=2.0)')
    c = fab.compare(base, helpers.snapshot(tmp_path, 'page1', new))
    page = tmp_path / 'diff.html'
    c.to_html(page)
    out = subprocess.run([helpers.NODE, helpers.HARNESS, str(page), '3'], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout)
    assert got['error'] is None
    status = {k.rsplit('/', 1)[-1].rsplit('.', 1)[-1]: v for k, v in got['diff'].items()}
    assert status['boost'] == 'implementation' and status['Algo'] == 'settings'
    html = page.read_text()
    assert 'boost' in html and 'implementation' in html


def test_methods_not_read_are_unknown_not_removed():
    full, bare = helpers.doc(cases.basics.Flow()), helpers.doc(cases.basics.Flow(), source=False)
    c = fab.compare(full, bare)
    assert not [x for x in c.changes if x['change'] == 'removed']
    assert any('not read' in u['reason'] for u in c.unknown)
    assert helpers.comp(bare, 'Flow')['inventory'] == 'not read'
    assert helpers.comp(full, 'Flow')['inventory'] == 'complete'


def test_opaque_on_both_sides_is_not_unchanged():
    ns = {}
    exec('class Opaque:\n    def predict(self, x):\n        return x\n', ns)
    d = helpers.doc(ns['Opaque']())
    c = fab.compare(d, d)
    assert c.summary()['unchanged'] == 0
    assert [u['key'] for u in c.unknown] == [d['components'][0]['key']]


def test_the_comparison_states_its_limits():
    c = fab.compare(helpers.doc(cases.basics.Flow()), helpers.doc(cases.basics.Flow()))
    limits = ' '.join(c.to_dict()['limits'])
    assert 'structural' in limits                    # fingerprints compare structure, not behaviour
    assert 'GLOBAL' in limits                        # global_obj uses a module-level object that is not followed


def test_a_changed_input_port_is_rewiring():
    c = fab.compare(_port_graph('features'), _port_graph('target'))
    assert ('model', 'rewired') in _kinds(c)
    assert 'target' in json.dumps(c.to_dict())


def test_a_change_of_evidence_alone_is_not_rewiring():
    src = textwrap.dedent('''
        def a(x): return x
        class M:
            def run(self, x, flag=True):
                {body}
    ''')
    m1 = _module('r5_ev1', src.format(body='return a(x)'))
    m2 = _module('r5_ev2', src.format(body='return a(x) if flag else x'))
    d1, d2 = helpers.doc(m1.M()), helpers.doc(m2.M())
    for d in (d1, d2):                               # same keys in both documents
        for comp in d['components']:
            comp['key'] = comp['key'].replace('r5_ev1', 'm').replace('r5_ev2', 'm')
    kinds = {x['change'] for x in fab.compare(d1, d2).changes if x['key'].endswith('#run')}
    assert 'evidence' in kinds and 'rewired' not in kinds


def test_a_replaced_estimator_type_is_reported_as_a_type_change():
    c = fab.compare(helpers.doc(Pipeline([('model', Ridge())])), helpers.doc(Pipeline([('model', Lasso())])))
    t = [x for x in c.changes if x['change'] == 'type']
    assert len(t) == 1 and t[0]['before'].endswith('Ridge') and t[0]['after'].endswith('Lasso')


def test_a_changed_module_constant_is_a_change(tmp_path):
    a = helpers.snapshot(tmp_path, 's0', CONSTANT_SOURCE)
    b = helpers.snapshot(tmp_path, 's1', CONSTANT_SOURCE.replace('FACTOR = 2', 'FACTOR = 3'))
    c = fab.compare(a, b)
    hit = [x for x in c.changes if x['key'].endswith('helper')]
    assert hit and hit[0]['change'] == 'constants'
    assert hit[0]['before'] == {'FACTOR': 2} and hit[0]['after'] == {'FACTOR': 3}
    assert 'algo' not in sys.modules


def test_same_source_in_two_processes_compares_empty(tmp_path):
    c = fab.compare(helpers.snapshot(tmp_path, 'p0', CONSTANT_SOURCE), helpers.snapshot(tmp_path, 'p1', CONSTANT_SOURCE))
    assert c.changes == [] and c.unknown == [] and c.summary()['unchanged'] == 3


def test_a_reordered_list_is_ambiguous_not_two_settings_changes():
    p, q = Ridge(alpha=1), Ridge(alpha=9)
    c = fab.compare(helpers.doc(cases.basics.Parent([p, q])), helpers.doc(cases.basics.Parent([q, p])))
    assert not [x for x in c.changes if x['change'] == 'settings']
    assert len(c.unknown) == 2 and all('order' in u['reason'] for u in c.unknown)


def test_declared_identities_match_across_positions():
    p, q = Ridge(alpha=1), Ridge(alpha=9)
    fab.station(id='low')(p)
    fab.station(id='high')(q)
    low2 = fab.station(id='low')(Ridge(alpha=1))         # the same identity on another object
    d1, d2 = helpers.doc(cases.basics.Parent([p, q])), helpers.doc(cases.basics.Parent([q, low2]))
    c = fab.compare(d1, d2)
    assert {(x['key'], x['change']) for x in c.changes} == {('low', 'moved'), ('high', 'moved')}
    assert helpers.comp(d1, 'models[0]')['identity'] == 'low'


def test_a_part_that_became_opaque_hides_its_whole_subtree():
    a, b = helpers.doc(cases.parts.Parent()), helpers.doc(cases.parts.Parent(cases.parts.Hidden()))
    assert cases.HITS == []
    for before, after in ((a, b), (b, a)):
        c = fab.compare(before, after)
        assert not [x for x in c.changes if x['change'] in ('added', 'removed') and '/child/' in x['key']], c.changes
        unknown = {u['key'] for u in c.unknown}
        assert any(k.endswith('child/leaf#predict') for k in unknown), unknown


def test_an_opaque_root_document_removes_nothing():
    a = helpers.doc(cases.parts.Parent())
    b = copy.deepcopy(a)
    r = b['components'][0]
    r.update(inventory='opaque', opaque=True, code=None)
    b['components'], b['edges'], b['containers'] = [r], [], []
    b['meta'].pop('architecture', None)
    assert fab.validate(b) == []
    for before, after in ((a, b), (b, a)):
        c = fab.compare(before, after)
        assert not [x for x in c.changes if x['change'] in ('added', 'removed')], c.changes
        assert c.summary()['unknown'] >= 4


def test_a_real_removal_is_still_removed():
    c = fab.compare(helpers.doc(cases.parts.Parent()), helpers.doc(cases.parts.Parent(cases.parts.Lone())))
    removed = {x['key'] for x in c.changes if x['change'] == 'removed'}
    assert any(k.endswith('child/leaf') for k in removed) and any(k.endswith('child/leaf#predict') for k in removed)


def test_mixed_ports_with_changed_evidence_compare():
    c = fab.compare(_ports('inferred'), _ports('potential'))
    assert {x['change'] for x in c.changes} == {'evidence'}
    json.loads(c.to_json())
    c.to_html()


def test_leaving_a_declared_room_is_reported():
    a = _rooms()
    b = copy.deepcopy(a)
    b['containers'] = [g for g in b['containers'] if g['component'] != 'a']
    assert fab.validate(b) == []
    moved = [x for x in fab.compare(a, b).changes if x['change'] == 'moved']
    assert [x['key'] for x in moved] == ['leaf']


def test_moving_between_declared_rooms_is_reported():
    a = _rooms()
    b = copy.deepcopy(a)
    leaf = next(c['id'] for c in b['components'] if c['name'] == 'leaf')
    for g in b['containers']:
        g['members'] = [m for m in g['members'] if m != leaf] + ([leaf] if g['component'] == 'b' else [])
    assert fab.validate(b) == []
    moved = [x for x in fab.compare(a, b).changes if x['change'] == 'moved']
    assert len(moved) == 1 and moved[0]['key'] == 'leaf' and moved[0]['before'] != moved[0]['after']


def test_blueprints_of_the_same_model_have_no_membership_changes():
    assert fab.compare(helpers.doc(cases.parts.Parent()), helpers.doc(cases.parts.Parent())).changes == []


@pytest.mark.parametrize('value', ['not available', -1, 1.5, None, [], {'n': 1}])
def test_odd_coverage_counts_never_crash_a_comparison(value):
    d = _plain()
    d['coverage']['not_followed'] = value
    d['coverage']['unresolved_calls'] = value
    try:
        c = fab.compare(d, _plain())
    except fab.ContractError:
        assert fab.validate(d) != []                 # refused only when the validator says why
        return
    assert fab.validate(d) == []
    assert any('coverage' in x for x in c.limits)    # and the comparison says it could not use the count
    c.to_json()
    c.to_html()


def test_unrelated_coverage_extensions_are_kept():
    d = _plain()
    d['coverage']['other_tool'] = {'anything': ['goes']}
    assert fab.validate(d) == []
    assert fab.compare(d, d).changes == []


def _with_loop(d):
    d['edges'][0]['loop'] = True
    return d


def _with_second_link(d):
    e = copy.deepcopy(d['edges'][0])
    e['id'] = 'another'
    d['edges'].append(e)
    return d


def _with_count(d):
    d['edges'][0]['count'] = 2
    d['edges'][0]['evidence_counts'] = {'declared': 2}
    return d


def _named_port_beside_unnamed(port):
    g = fab.Graph('p')
    x, y = g.input('x'), g.step('y')
    g.connect(x, y)
    if port:
        g.connect(x, y, port='X')
    return g.to_contract()


REWIRED = {   # a change to a declared link, and nothing else, is reported as rewiring
    'loop-flag': (_link(), _with_loop(_link())),
    'multiplicity': (_link(), _with_second_link(_link())),
    'count': (_graph(), _with_count(_graph())),
    'label': (_graph('features'), _graph('residual')),
    'named-port-beside-unnamed': (_named_port_beside_unnamed(False), _named_port_beside_unnamed(True)),
}


@pytest.mark.parametrize('case', list(REWIRED))
def test_a_changed_declared_link_is_rewiring(case):
    a, b = REWIRED[case]
    assert fab.validate(b) == []
    assert {x['change'] for x in fab.compare(a, b).changes} == {'rewired'}


def test_the_limits_say_run_counts_are_not_compared():
    assert any('how often' in x for x in fab.compare(_graph(), _graph()).limits)


def test_partial_revision_and_expansion_keep_their_keys(tmp_path):
    r0, r1, r2 = _rev(tmp_path, 0, 'm.component'), _rev(tmp_path, 1, 'm.component'), _rev(tmp_path, 2, 'm.Full()')
    edit = fab.compare(r0, r1).summary()
    assert (edit['added'], edit['removed'], edit['unknown'], edit['implementation']) == (1, 0, 0, 1)
    grow = fab.compare(r1, r2)
    s = grow.summary()
    assert s['removed'] == 0 and s['implementation'] == 0 and s['unknown'] == 0
    added = sorted(x['key'] for x in grow.changes if x['change'] == 'added')
    assert added == ['partial_model.Full', 'partial_model.Full#fit', 'partial_model.Full#predict']
    kept = {'partial_model.helper', 'partial_model.smooth', 'partial_model.component'}
    assert kept <= set(grow._both)
    assert {x['key'] for x in grow.changes if x['change'] == 'stage'} == kept     # now reached from fit and predict
