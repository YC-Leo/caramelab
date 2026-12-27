"""How certain each link is: a call is inferred only when it happens on every path that completes; branches, early
returns, exceptions, context managers, loops and earlier failing expressions make it potential."""


import importlib.util
import os
import sys
import textwrap

import pytest


from . import cases, helpers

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


_DOCS = {}


def _calls_of(cls, method):
    if cls not in _DOCS:
        _DOCS[cls] = helpers.doc(cls())
    return helpers.calls(_DOCS[cls], method)


EXACT = object()          # the row lists every call the method makes
ANY = {None, 'potential'}  # the call may be left out or drawn as potential

# 'inferred': the call happens on every path that completes without an error; 'potential': on some paths only.
CALLS = [
    # branches and early returns
    (cases.basics.Flow, 'predict', {'a': 'potential', 'b': 'potential'}),
    (cases.basics.Flow, 'dead', {'a': 'inferred', EXACT: True}),                  # unreachable code is not drawn
    (cases.basics.Flow, 'guarded', {'a': 'inferred'}),                            # a conditional raise weakens nothing
    # exceptions, finally, match guards, generators
    (cases.exceptions.Flow, 'caught', {'scale': 'potential', 'fallback': 'potential'}),
    (cases.exceptions.Flow, 'caught_then_continue', {'prepare': 'inferred', 'scale': 'potential', 'finish': 'inferred'}),
    (cases.exceptions.Flow, 'with_else', {'scale': 'potential', 'finish': 'potential'}),
    (cases.exceptions.Flow, 'reraised', {'prepare': 'inferred', 'scale': 'inferred', 'finish': 'inferred', EXACT: True}),
    (cases.exceptions.Flow, 'with_finally', {'prepare': 'inferred', 'cleanup': 'inferred', 'finish': 'inferred', EXACT: True}),
    (cases.exceptions.Flow, 'matched', {'guard': 'potential', 'scale': 'potential', 'fallback': 'potential'}),
    (cases.exceptions.Flow, 'deferred', {'scale': ANY}),                          # a generator body may never run
    # an earlier expression that may raise, a returning finally, context managers, chained comparisons
    (cases.skips.Skips, 'attribute_first', {'finish': 'potential'}),
    (cases.skips.Skips, 'nested_first', {'prepare': 'inferred', 'finish': 'potential'}),
    (cases.skips.Skips, 'finally_returns', {'prepare': 'inferred', 'finish': 'potential'}),
    (cases.skips.Skips, 'unknown_manager', {'prepare': 'inferred', 'finish': 'potential', 'optimize': 'inferred'}),
    (cases.skips.Skips, 'known_manager', {'prepare': 'inferred', 'finish': 'inferred', 'optimize': 'inferred', EXACT: True}),
    (cases.skips.Skips, 'chained', {'prepare': 'inferred', 'finish': 'potential'}),
    (cases.skips.Skips, 'simple_first', {'prepare': 'inferred', 'finish': 'potential'}),
    # a manager passes errors through only when it is proven to be a known library object; a call is certain only
    # when nothing evaluated before it can fail
    (cases.managers.Flow, 'named_like_numpy', {'prepare': 'inferred', 'finish': 'potential'}),
    (cases.managers.Flow, 'shadowed_module', {'prepare': 'inferred', 'finish': 'potential'}),
    (cases.managers.Flow, 'proven_numpy', {'prepare': 'inferred', 'finish': 'inferred'}),
    (cases.managers.Flow, 'proven_warnings', {'prepare': 'inferred', 'finish': 'inferred'}),
    (cases.managers.Flow, 'receiver_first', {'finish': 'potential'}),
    (cases.managers.Flow, 'local_receiver_first', {'finish': 'potential'}),
    (cases.managers.Flow, 'unbound_name_first', {'prepare': 'potential'}),
    (cases.managers.Flow, 'bound_name_first', {'prepare': 'inferred', 'finish': 'potential'}),
    (cases.managers.Flow, 'local_argument', {'prepare': 'inferred', 'finish': 'potential'}),
    (cases.managers.Flow, 'conditional_argument', {'prepare': 'potential', 'finish': 'potential'}),
]


@pytest.mark.parametrize('cls, method, expected', CALLS,
                         ids=[f'{c.__module__.rsplit(".", 1)[-1]}-{m}' for c, m, _ in CALLS])
def test_call_evidence(cls, method, expected):
    got = _calls_of(cls, method)
    want = {k: v for k, v in expected.items() if k is not EXACT}
    if expected.get(EXACT):
        assert got == want, got
    for callee, ev in want.items():
        assert got.get(callee) in ev if isinstance(ev, set) else got.get(callee) == ev, (callee, got)


def test_a_value_overwritten_on_some_paths_is_potential_data():
    d = helpers.doc(cases.basics.Flow())
    data = {(s, t, ev) for s, t, k, ev in helpers.edges(d, kind='data')}
    # in `branches`, z = a(x) is replaced by b(x) when flag is set: neither producer reaches c on every path
    # (the data edges of all methods are merged per pair, so check the evidence counts on the a->c edge)
    n = helpers.names(d)
    ac = [e for e in d['edges'] if e['kind'] == 'data' and n[e['src']] == 'a' and n[e['dst']] == 'c']
    assert ac and all(e['evidence'] == 'potential' for e in ac), ac
    assert ('b', 'c', 'potential') in data


def test_a_value_through_an_unknown_callable_is_not_inferred_data():
    src = textwrap.dedent('''
        def a(x): return x
        def c(x): return x
        class M:
            def run(self, x, callback):
                z = a(x)
                return c(callback(z))
    ''')
    m = _module('tmp_callback', src)
    d = helpers.doc(m.M())
    data = helpers.edges(d, kind='data')
    assert ('a', 'c', 'data', 'inferred') not in data
    assert any('callback' in u for c in d['components'] for u in (c.get('unresolved') or []))


def test_a_value_changed_in_a_loop_is_potential():
    src = textwrap.dedent('''
        def a(x): return x
        def c(x): return x
        class M:
            def run(self, x, n):
                z = x
                for _ in range(n):
                    z = a(z)
                return c(z)
    ''')
    d = helpers.doc(_module('tmp_loop', src).M())
    assert ('a', 'c', 'data', 'potential') in helpers.edges(d, kind='data')
    assert ('run', 'c', 'call', 'inferred') in helpers.edges(d, kind='call')


def test_links_have_distinct_kinds():
    from caramelab.dessertfab._contract import EDGE_KINDS
    assert {'call', 'data', 'state'} <= set(EDGE_KINDS)


def test_state_written_in_one_method_and_read_in_another():
    d = helpers.doc(cases.basics.Flow())
    state = helpers.edges(d, kind='state')
    assert ('fit', 'transform', 'state', 'potential') in state
    labels = {e['label'] for e in d['edges'] if e['kind'] == 'state'}
    assert {'state', 'coef_'} <= labels
    fit = helpers.comp(d, 'fit')
    assert fit['state'] == {'writes': ['coef_', 'state'], 'reads': []}
    assert helpers.comp(d, 'transform')['state'] == {'writes': [], 'reads': ['coef_', 'state']}


def test_a_value_stored_and_read_in_one_method_is_data():
    src = textwrap.dedent('''
        def a(x): return x
        def c(x): return x
        class M:
            def run(self, x):
                self.tmp = a(x)
                return c(self.tmp)
    ''')
    assert ('a', 'c', 'data', 'inferred') in helpers.edges(helpers.doc(_module('tmp_attr', src).M()), kind='data')


def test_a_call_into_a_stored_object_that_is_not_a_part_is_listed_not_dropped():
    d = helpers.doc(cases.basics.UsesCombiner())
    notes = ' '.join(helpers.comp(d, 'predict').get('unresolved') or [])
    assert 'self.combiner.combine' in notes
    assert d['coverage']['not_followed'] >= 1
    assert 'coef_' not in notes                     # a method of stored data is not a call into user code
