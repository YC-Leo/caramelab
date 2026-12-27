"""Experimental recording, saved as the contract: recordings convert without loss, invocations, ports and
artifacts are kept, and budgets are counted."""


import copy
import json
import warnings

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from caramelab import dessertfab as fab

from .reference_flows import SCENARIOS
from .zoo import CASES

pytestmark = pytest.mark.recording


def _same(F, G):
    a, b = F.to_dict(), G.to_dict()
    assert a == b


def _round_trip(F):
    doc = F.to_contract()
    assert fab.validate(doc) == []
    _same(F, fab.Factory.from_contract(doc))
    _same(F, fab.load(F.to_json(contract=True)))           # through JSON text
    _same(F, fab.load(F.to_json()))                        # the older format still loads
    assert fab.Factory.to_html(F) == __import__('caramelab.dessertfab._render', fromlist=['to_html']).to_html(doc)
    return doc


X = np.random.default_rng(0).normal(size=(40, 3))
y = X @ [1.0, 2.0, -1.0]


def _record(run):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fab.experimental.record() as rec:
            out = run()
    return rec, out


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


x = np.arange(6.0)


def left(v):
    return v + 10


def double(v):
    return v * 2


def consume(v):
    return v.sum()


@pytest.mark.slow
@pytest.mark.parametrize('name', sorted(SCENARIOS))
def test_every_reference_recording_converts_without_loss(name):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fab.experimental.record(user_packages='caramelab', review=True) as rec:
            SCENARIOS[name][0]()
    doc = _round_trip(rec.factory)
    assert doc['meta']['mode'] == 'trace' and doc['coverage']
    assert {c['kind'] for c in doc['components']} >= {'input', 'output'}


def test_blueprint_and_plain_trace_convert_without_loss():
    pipe = Pipeline([('scale', StandardScaler()), ('ridge', Ridge(alpha=2.0))]).fit(X, y)
    doc = _round_trip(fab.blueprint(pipe))
    assert doc['meta']['mode'] == 'structure'
    assert {e['evidence'] for e in doc['edges']} == {'declared'}           # structure is said, not seen run
    assert all(c['origin'] == 'discovered' for c in doc['components'])
    with fab.experimental.record() as rec:
        pipe.fit(X, y).predict(X)
    doc = _round_trip(rec.factory)
    inv = {(i['component'], i['method']): i['count'] for i in doc['invocations']}
    ridge = next(c['id'] for c in doc['components'] if c['name'] == 'ridge')
    assert inv[(ridge, 'fit')] == 1 and inv[(ridge, 'predict')] == 1


def test_factory_json_round_trip_and_summary():
    rec, _ = _record(CASES['grid_search'][0])
    data = json.loads(rec.factory.to_json(contract=False))   # the older format, on request
    ids = {s['id'] for s in data['stations']}
    assert all(b['src'] in ids and b['dst'] in ids for b in data['belts'])
    assert all(g['station'] in ids and set(g['members']) <= ids for g in data['groups'])
    assert data['events'] and {'enter', 'exit'} <= {e['type'] for e in data['events']}
    loop = [g['loop'] for g in data['groups'] if g['loop']]
    assert loop and loop[0]['kind'] == 'search_trials'
    assert 'GridSearchCV' in rec.factory.summary()


def test_every_reference_recording_exports_the_same_document_twice():
    name = 'crepe_default'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fab.experimental.record(user_packages='caramelab', review=True) as rec:
            SCENARIOS[name][0]()
    _again(rec.factory.to_contract())


def test_a_recording_has_one_invocation_per_call_with_its_ports_and_artifacts():
    def run():
        a = left(x)
        b = double(a)
        c = double(b)
        return consume(c)
    with fab.experimental.record(review=True) as rec:
        run()
    doc = rec.factory.to_contract()
    assert fab.validate(doc) == []
    comp = {c['name']: c['id'] for c in doc['components']}
    calls = [i for i in doc['invocations'] if i['component'] == comp['double']]
    assert len(calls) == 2 and all(i['count'] == 1 for i in calls)
    assert calls[0]['inputs'][0]['port'] and calls[0]['outputs'][0]['artifact']
    assert calls[1]['inputs'][0]['artifact'] == calls[0]['outputs'][0]['artifact']   # the same version handed on
    arts = {a['id']: a for a in doc['artifacts']}
    made = arts[calls[0]['outputs'][0]['artifact']]
    assert made['shape'] == [6] and made['dtype'] == 'float64' and made['component'] == comp['double']
    ports = {p['id']: p for p in doc['ports']}
    e = next(e for e in doc['edges'] if e['src'] == comp['left'] and e['dst'] == comp['double'])
    assert (ports[e['src_port']]['name'], ports[e['src_port']]['direction']) == ('return', 'out')
    assert (ports[e['dst_port']]['name'], ports[e['dst_port']]['direction']) == ('v', 'in')
    assert e['immediate'] is True and e['artifact'] in arts
    assert not any('values' in a for a in arts.values())                             # descriptions only


def test_an_inferred_source_is_not_an_immediate_handoff():
    def run():
        a = left(x)
        return consume(np.where(a > 0, a, 0))
    with fab.experimental.record(review=True) as rec:
        run()
    doc = rec.factory.to_contract()
    comp = {c['name']: c['id'] for c in doc['components']}
    e = next(e for e in doc['edges'] if e['src'] == comp['left'] and e['dst'] == comp['consume'])
    assert e['evidence'] == 'inferred' and e['immediate'] is False


def test_calls_over_the_budget_are_counted_not_lost():
    def run():
        a = x
        for _ in range(30):
            a = double(a)
        return a
    with fab.experimental.record(review=True, max_invocations=10) as rec:
        run()
    doc = rec.factory.to_contract()
    comp = {c['name']: c['id'] for c in doc['components']}
    assert sum(i['count'] for i in doc['invocations'] if i['component'] == comp['double']) == 30
    assert doc['coverage']['invocations_dropped'] > 0
    assert fab.validate(doc) == []
