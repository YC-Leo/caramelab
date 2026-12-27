"""The saved document (contract 1.0): the validator, the published JSON Schema, loading from text, files and dicts,
plain-JSON inputs only, foreign documents and their extensions, and documents that are malformed or hostile."""


import copy
import json
import pathlib
import subprocess

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from caramelab import dessertfab as fab
from caramelab.dessertfab import _contract

from . import cases, helpers


def _doc(**over):
    doc = dict(format=fab.CONTRACT, meta=dict(mode='declared'),
               components=[dict(id='a', name='a', kind='input'), dict(id='b', name='b', kind='object'),
                           dict(id='c', name='c', kind='object')],
               edges=[dict(id='e1', kind='data', src='a', dst='b', source='declared', evidence='declared'),
                      dict(id='e2', kind='data', src='b', dst='c', source='declared', evidence='declared')],
               containers=[])
    doc.update(over)
    return doc


X = np.random.default_rng(0).normal(size=(40, 3))
y = X @ [1.0, 2.0, -1.0]


def _kept(original, exported, path='doc'):
    """Every field of `original` is in `exported` with the same value (records matched by id)."""
    if isinstance(original, dict):
        assert isinstance(exported, dict), path
        for k, v in original.items():
            assert k in exported, f'{path}.{k} lost'
            _kept(v, exported[k], f'{path}.{k}')
    elif isinstance(original, list) and original and all(isinstance(r, dict) and 'id' in r for r in original):
        by_id = {r.get('id'): r for r in exported if isinstance(r, dict)}
        for r in original:
            assert r['id'] in by_id, f'{path}: record {r["id"]!r} lost'
            _kept(r, by_id[r['id']], f'{path}[{r["id"]}]')
    else:
        assert original == exported, f'{path}: {original!r} became {exported!r}'


def _again(doc):
    """Load and export twice: the first export keeps the document, the second changes nothing."""
    one = fab.load(copy.deepcopy(doc)).to_contract()
    _kept(doc, one)
    assert fab.validate(one) == []
    two = fab.load(json.loads(json.dumps(one))).to_contract()
    assert two == one
    return one


def _port_graph(port):
    g = fab.Graph('port change')
    x = g.input('X')
    y = g.step('model', inputs={port: x})
    g.output('out', inputs=y)
    return g


def _plain():
    return helpers.doc(cases.partial.TrainOnly())


def _with_extension(value):
    d = _plain()
    d['extension_payload'] = value
    return d


def _with_meta(value):
    d = _plain()
    d['meta']['note'] = value
    return d


def _subclassed():
    d = _plain()
    d['meta'] = cases.hooks.NestedDict(d['meta'])
    d['components'] = cases.hooks.NestedList(d['components'])
    return d


def _subclassed_key():
    d = _plain()
    d['meta'] = {cases.hooks.KeyStr(k): v for k, v in d['meta'].items()}
    return d


def _base():
    return helpers.doc(cases.managers.Flow())


ODD = ['text', ['x'], [{'w': 'v'}], False, None, 3, -1, 1.5, {'a': {'b': [1]}}]


def _set(path, value):
    def apply(d):
        target = d['components'][1] if path[0] == 'component' else d.setdefault(path[0], {})
        for k in path[1:-1]:
            if not isinstance(target.get(k), dict):
                target[k] = {}
            target = target[k]
        target[path[-1]] = value
    return apply


FIELDS = [('meta', k) for k in ('libraries', 'architecture', 'adapters', 'coverage', 'sampling', 'review', 'diff',
                                'diff_rows', 'diff_removed', 'diff_limits', 'python', 'title', 'warnings', 'created',
                                'factory_format', 'my_tool')] + \
         [('coverage', k) for k in ('read', 'opaque', 'limited', 'events_dropped', 'my_tool')] + \
         [('views', 'my_view'), ('component', 'dessert'), ('component', 'settings', 'alpha'),
          ('component', 'code', 'constants', 'K')]


def _page_ok(html, tmp_path, name):
    if helpers.NODE is None:
        return
    p = tmp_path / f'{name}.html'
    p.write_text(html, encoding='utf-8')
    out = subprocess.run([helpers.NODE, helpers.HARNESS, str(p), '30'], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-500:]
    res = json.loads(out.stdout)
    assert not res.get('error'), res.get('error')


def _foreign():
    g = fab.Graph('holdout')
    a = g.input('x')
    b = g.step('step', inputs={'x': a})
    g.connect(b, b, loop=True)
    d = g.to_contract()
    d['meta']['mode'] = 'import'
    d['events'] = [{'component': b.id, 'type': 'enter', 't': .1, 'method': 'fit', 'custom': 'preserve'}]
    d['invocations'] = [dict(id=b.id + '.fit', component=b.id, method='fit', count=1, seconds=.123456789),
                        dict(id=b.id + '.fit+', component=b.id, method='fit', count=2, seconds=.2)]
    d['components'][0]['extra_note'] = {'other': 'field'}
    d['views'] = {'custom': ['one']}
    return d


_BAD = {
    'malformed_evidence': lambda q: q['edges'][0].update(evidence=[]),
    'malformed_source': lambda q: q['edges'][0].update(source={}),
    'bad_invocation_refs': lambda q: q['invocations'][0].update(inputs=[{'port': 'missing', 'artifact': 'missing'}]),
    'orphan_artifact': lambda q: q.update(artifacts=[{'id': 'orphan', 'component': 'missing', 'port': 'missing'}]),
    'bad_pairs': lambda q: q['edges'][0].update(port_pairs=[['bogus', 'bogus']], artifacts=['bogus']),
    'immediate_vs_handoffs': lambda q: q['edges'][0].update(immediate=True, handoffs={'ancestry': 9}),
}


def _paths(x, path=()):
    if isinstance(x, dict):
        for k, v in x.items():
            yield path + (k,)
            yield from _paths(v, path + (k,))
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield path + (i,)
            yield from _paths(v, path + (i,))


def left(v):
    return v + 10


def right(v):
    return v - 10


def _rich_declared_doc():
    g = fab.Graph('custom multimodal')
    a = g.input('features')
    b = g.step('model', inputs={'left': a, 'right': a})
    c = g.output('score', inputs=b)
    g.connect(b, b, loop=True)
    return g.to_contract(), a, c


def _bad_cases():
    d, a, c = _rich_declared_doc()
    cases = {
        'bad_name': lambda d: d['components'][0].update(name=7),
        'bad_event': lambda d: d.update(events=[{'component': 'missing', 'type': 'enter'}]),
        'bad_count': lambda d: d['edges'][0].update(count=-1),
        'bad_member_type': lambda d: d.update(containers=[dict(id='room', component=a.id, members=None)]),
        'bad_port_owner': lambda d: (d.update(ports=[dict(id='p', component=c.id, name='data', direction='in',
                                                         artifact='missing')]), d['edges'][0].update(src_port='p')),
        'declared_observed': lambda d: d['edges'][0].update(evidence='observed'),
        'bad_counts': lambda d: d['edges'][0].update(count=1, evidence_counts={'bogus': 99}),
        'cycle_source_bypass': lambda d: d['edges'][-1].update(loop=False, source='trace'),
        'unhashable_reference': lambda d: d['edges'][0].update(src=['features']),
        'components_not_objects': lambda d: d.update(components=[1, None]),
    }
    out = {}
    for name, edit in cases.items():
        bad = copy.deepcopy(d)
        edit(bad)
        out[name] = bad
    return out


def test_validator_accepts_a_minimal_document_and_names_every_problem():
    assert fab.validate(_doc()) == []
    bad = _doc(format='other', components=[dict(id='a', name='a', kind='input'), dict(id='a', name='x', kind='object'),
                                           dict(id='b', name='b', kind='robot')],
               edges=[dict(id='e1', kind='data', src='a', dst='zz', source='declared', evidence='sure')])
    problems = fab.validate(bad)
    text = ' | '.join(problems)
    for expected in ('format must be', "duplicate id 'a'", "kind 'robot'", "unknown dst 'zz'", "evidence 'sure'"):
        assert expected in text, (expected, problems)
    with pytest.raises(fab.ContractError) as err:
        fab.Factory.from_contract(bad)
    assert len(err.value.problems) == len(problems)


def test_validator_checks_rooms_and_unmarked_cycles():
    two_rooms = _doc(containers=[dict(id='g1', component='b', members=['c']), dict(id='g2', component='a', members=['c'])])
    assert any('in two containers' in p for p in fab.validate(two_rooms))
    loop_room = _doc(containers=[dict(id='g1', component='b', members=['c']), dict(id='g2', component='c', members=['b'])])
    assert any('cycle' in p for p in fab.validate(loop_room))
    back = dict(id='e3', kind='data', src='c', dst='b', source='declared', evidence='declared')
    assert any('closes a cycle' in p for p in fab.validate(_doc(edges=_doc()['edges'] + [back])))
    assert fab.validate(_doc(edges=_doc()['edges'] + [dict(back, loop=True)])) == []
    traced = [dict(e, source='trace', evidence='observed') for e in _doc()['edges'] + [back]]
    assert fab.validate(_doc(meta=dict(mode='trace'), edges=traced)) == []      # runs may pass data back and forth


def test_documents_from_other_tools_with_their_own_ids_draw():
    doc = _doc(components=[dict(id='load-raw', name='load', kind='input'), dict(id='fit-1', name='gbm', kind='object',
                                                                               role='model', settings={'depth': 4}),
                           dict(id='out', name='scores', kind='output')],
               edges=[dict(id='x1', kind='data', src='load-raw', dst='fit-1', source='declared', evidence='declared'),
                      dict(id='x2', kind='data', src='fit-1', dst='out', source='declared', evidence='declared')])
    F = fab.load(doc)
    assert [s.name for s in F.stations] == ['load', 'gbm', 'scores']
    assert F.station('scores').role == 'output' and F.station('gbm').params == {'depth': 4}
    assert '<canvas id="c">' in F.to_html()


def test_published_schema_matches_the_code():
    path = pathlib.Path(__file__).parents[2] / 'docs' / 'dessertfab' / 'contract-1.0.schema.json'
    assert json.loads(path.read_text()) == _contract.SCHEMA
    jsonschema = pytest.importorskip('jsonschema')
    pipe = Pipeline([('scale', StandardScaler()), ('ridge', Ridge())]).fit(X, y)
    jsonschema.validate(fab.blueprint(pipe).to_contract(), _contract.SCHEMA)
    jsonschema.validate(_doc(), _contract.SCHEMA)


def test_foreign_ids_kinds_and_unknown_fields_survive():
    doc = dict(format=fab.CONTRACT, meta=dict(mode='import', tool='other-tool', run='r-17'),
               components=[dict(id='load-raw', name='load', kind='input', owner='data team'),
                           dict(id='svc', name='feature store', kind='external'),
                           dict(id='fit-1', name='gbm', kind='object', role='model', settings={'depth': 4}),
                           dict(id='out', name='scores', kind='output')],
               edges=[dict(id='x1', kind='data', src='load-raw', dst='svc', source='declared', evidence='declared'),
                      dict(id='x2', kind='depends', src='svc', dst='fit-1', source='annotation', evidence='declared',
                           note='refreshed nightly'),
                      dict(id='x3', kind='control', src='fit-1', dst='svc', source='declared', evidence='declared'),
                      dict(id='x4', kind='data', src='fit-1', dst='out', source='declared', evidence='declared')],
               containers=[], custom={'any': 'thing'})
    one = _again(doc)
    assert {c['id']: c['kind'] for c in one['components']} == {'load-raw': 'input', 'svc': 'external',
                                                               'fit-1': 'object', 'out': 'output'}
    F = fab.load(doc)
    assert F.station_by_id('fit-1').name == 'gbm' and '<canvas id="c">' in F.to_html()


def test_unknown_fields_of_foreign_documents_survive():
    d = _port_graph('X').to_contract()
    d['components'][0]['x_vendor'] = {'keep': [1, 2.5]}
    d['x_tool'] = {'version': '9'}
    q = fab.load(d).to_contract()
    assert q['x_tool'] == {'version': '9'}
    assert q['components'][0]['x_vendor'] == {'keep': [1, 2.5]}
    assert fab.load(q).to_contract() == q


def test_to_json_writes_the_contract_by_default_and_legacy_on_request(tmp_path):
    F = fab.blueprint(cases.basics.Flow())
    assert json.loads(F.to_json())['format'] == fab.CONTRACT
    legacy = json.loads(F.to_json(contract=False))
    assert legacy['format'].startswith('dessertfab/0.')
    for text in (F.to_json(), F.to_json(contract=False)):
        assert fab.validate(fab.load(text).to_contract()) == []


@pytest.mark.parametrize('make', [
    lambda: type('FactoryTrap', (fab.Factory,), {'to_contract': lambda self: cases.HITS.append('to_contract')})(
        mode='blueprint'),
    lambda: type('GraphTrap', (fab.Graph,), {'to_contract': lambda self: cases.HITS.append('to_contract')})('g'),
    lambda: cases.hooks.PathTrap('/one'),
    lambda: cases.hooks.PathLikeTrap(),
    lambda: cases.hooks.DictSubclassTrap(format='dessertfab/1.0'),
    lambda: cases.hooks.Duck(),
    lambda: cases.metaclass_hooks.Spoof(),
], ids=['factory-subclass', 'graph-subclass', 'path-subclass', 'pathlike', 'dict-subclass', 'property-to-contract',
        'hooked-pathlike'])
def test_inputs_of_unsupported_types_are_refused_without_calling_them(make):
    obj = make()
    cases.HITS.clear()
    with pytest.raises(TypeError):
        fab.compare(obj, obj)
    with pytest.raises(TypeError):
        fab.load(obj)
    assert cases.HITS == []


def test_supported_inputs_still_work(tmp_path):
    F = fab.blueprint(cases.parts.Lone())
    p = tmp_path / 'lone.json'
    F.to_json(str(p))
    for x in (F, F.to_contract(), F.to_json(), str(p), p, pathlib.PurePath(p)):
        assert fab.compare(x, F).changes == []
    g = fab.Graph('g')
    g.step('s')
    assert fab.compare(g, g).changes == []


@pytest.mark.parametrize('text', ['[]', 'null', '{bad', '   ', '3'])
def test_text_that_is_not_a_document_is_a_contract_error(text):
    with pytest.raises(fab.ContractError):
        fab.compare(text, text)
    with pytest.raises(fab.ContractError):
        fab.load(text)


def test_a_missing_path_is_an_io_error_for_both():
    for x in ('/nonexistent/missing.json', pathlib.Path('/nonexistent/missing.json')):
        with pytest.raises(FileNotFoundError):
            fab.compare(x, x)
        with pytest.raises(FileNotFoundError):
            fab.load(x)


@pytest.mark.parametrize('make', [
    lambda: _with_extension(cases.hooks.Callback()),
    lambda: _with_extension([1, {'deep': cases.hooks.Callback()}]),
    lambda: _with_meta(cases.hooks.Callback()),
    _subclassed,
    _subclassed_key,
    lambda: _with_extension({1: 'not a text key'}),
    lambda: _with_extension({'s': {1, 2}}),
    lambda: _with_extension(cases.metaclass_hooks.Plain()),
    lambda: _with_extension(cases.metaclass_hooks.Spoof()),
    lambda: _with_extension([1, cases.metaclass_hooks.Spoof()]),
    lambda: _with_extension({'k': cases.metaclass_hooks.Plain()}),
    lambda: _with_extension({'deep': [{'deeper': cases.metaclass_hooks.Spoof()}]}),
], ids=['extension-object', 'nested-object', 'meta-object', 'container-subclasses', 'key-subclass', 'int-key', 'set',
        'equals-nothing', 'equals-everything', 'hooked-in-list', 'hooked-in-dict', 'hooked-deep'])
def test_documents_with_non_json_values_are_refused_without_running_them(make):
    d = make()
    cases.HITS.clear()
    for fn in (fab.load, lambda x: fab.compare(x, x), fab.validate):
        with pytest.raises(fab.ContractError):
            r = fn(d)
            if isinstance(r, list) and r:          # validate() reports instead of raising
                raise fab.ContractError(r)
    assert cases.HITS == []


def test_a_cycle_is_refused():
    d = _plain()
    loop = []
    loop.append(loop)
    d['extension_payload'] = loop
    with pytest.raises(fab.ContractError):
        fab.load(d)
    with pytest.raises(fab.ContractError):
        fab.compare(d, d)


def test_plain_foreign_extensions_are_kept():
    d = _plain()
    d['extension_payload'] = {'tool': 'other', 'values': [1, 2.5, None, True, 'x'], 'nested': {'k': []}}
    from collections import OrderedDict
    for x in (d, OrderedDict(d), json.dumps(d)):
        F = fab.load(x)
        assert F.to_contract()['extension_payload'] == d['extension_payload']
        assert fab.compare(x, d).changes == []


def test_load_does_not_change_the_callers_document():
    d = _plain()
    before = json.dumps(d, sort_keys=True)
    fab.load(d)
    fab.compare(d, d)
    assert json.dumps(d, sort_keys=True) == before


def test_a_malformed_file_is_a_contract_error_for_any_path_type(tmp_path):
    p = tmp_path / 'bad.json'
    p.write_text('private-contents that are not JSON')
    for x in (str(p), p):
        with pytest.raises(fab.ContractError) as e1:
            fab.load(x)
        with pytest.raises(fab.ContractError) as e2:
            fab.compare(x, x)
        for e in (e1, e2):
            assert 'private-contents' not in str(e.value)       # the file's contents are not echoed


@pytest.mark.parametrize('field', FIELDS, ids=['.'.join(f) for f in FIELDS])
def test_odd_values_in_known_fields_are_refused_or_handled(field, tmp_path):
    base = _base()
    for i, value in enumerate(ODD):
        d = copy.deepcopy(base)
        _set(field, value)(d)
        problems = fab.validate(d)
        if problems:
            with pytest.raises(fab.ContractError):
                fab.load(d)
            with pytest.raises(fab.ContractError):
                fab.compare(d, base)
            continue
        F = fab.load(d)
        F.to_json()
        F.to_json(contract=False)
        c = fab.compare(d, base)
        c.to_json()
        fab.compare(base, d).to_json()
        _page_ok(F.to_html(), tmp_path, f'load{i}')
        _page_ok(c.to_html(), tmp_path, f'diff{i}')


def test_foreign_fields_of_any_shape_are_kept():
    d = _base()
    for v in ODD:
        d['meta']['my_tool'] = v
        d['coverage']['my_tool'] = v
        assert fab.validate(d) == []
        out = fab.load(d).to_contract()
        assert out['meta']['my_tool'] == v and out['coverage']['my_tool'] == v


def test_foreign_invocations_events_and_precision_survive_load():
    d = _foreign()
    assert fab.validate(d) == []
    one = fab.load(copy.deepcopy(d)).to_contract()
    assert one['invocations'] == d['invocations']               # ids, counts and full precision as given
    assert one['events'] == d['events']                         # including the unknown 'custom' field
    assert one['components'][0]['extra_note'] == {'other': 'field'} and one['views'] == {'custom': ['one']}
    assert fab.load(json.loads(json.dumps(one))).to_contract() == one
    assert fab.validate(one) == []


@pytest.mark.parametrize('case', sorted(_BAD))
def test_bad_documents_are_reported_not_raised(case):
    q = _foreign()
    _BAD[case](q)
    problems = fab.validate(q)
    assert isinstance(problems, list) and problems, case
    with pytest.raises(fab.ContractError):
        fab.load(q)


def test_every_field_replaced_by_every_wrong_type_never_raises():
    base = _foreign()
    for p in list(_paths(base)):
        for wrong in ([], {}, None, 7, 'x', -1.5, [None], {'id': []}):
            q = copy.deepcopy(base)
            node = q
            for k in p[:-1]:
                node = node[k]
            node[p[-1]] = wrong
            out = fab.validate(q)                               # must not raise
            assert isinstance(out, list)
            try:
                fab.load(q)
            except fab.ContractError:
                pass                                            # the only exception allowed


def test_a_rich_declared_document_is_valid_before_editing():
    assert fab.validate(_rich_declared_doc()[0]) == []


@pytest.mark.parametrize('case', sorted(_bad_cases()))
def test_malformed_or_contradictory_documents_are_rejected_without_raising(case):
    problems = fab.validate(_bad_cases()[case])
    assert isinstance(problems, list) and problems, case


@pytest.mark.parametrize('case', sorted(_bad_cases()))
def test_what_the_json_schema_rejects_the_validator_rejects(case):
    jsonschema = pytest.importorskip('jsonschema')
    from caramelab.dessertfab._contract import SCHEMA
    doc = _bad_cases()[case]
    if list(jsonschema.Draft202012Validator(SCHEMA).iter_errors(doc)):
        assert fab.validate(doc)
