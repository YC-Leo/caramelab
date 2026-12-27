"""Describing a pipeline by hand with Graph: inputs, steps, outputs, rooms, loops, ports and control links."""


import copy
import json
import os
import subprocess
import sys
import textwrap

import pytest

from caramelab import dessertfab as fab

HELLO = '''
from caramelab import dessertfab as fab

g = fab.Graph('churn model')
raw = g.input('customers', schema=['age', 'plan', 'spend'])
clean = g.step('clean', role='impute', inputs=raw)
feats = g.step('features', role='encode', inputs=clean)
labels = g.input('labels', role='target')
model = g.step('gbm', role='model', family='tree_ensemble', inputs={'X': feats, 'y': labels},
               settings={'n_estimators': 300})
g.output('scores', inputs=model)
page = g.to_html()
'''


def left(v):
    return v + 10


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


def _rich():
    g = fab.Graph('custom multimodal')
    a = g.input('features')
    b = g.step('model', inputs={'left': a, 'right': a})
    g.output('score', inputs=b)
    g.connect(b, b, loop=True)
    d = g.to_contract()
    d['artifacts'] = [{'id': 'data-v1', 'dtype': 'float64', 'shape': [2], 'description': 'features'}]
    # Graph already made ports 'left' and 'right' for the dict inputs; 'left' is replaced by a hand-written one
    d['ports'] = [p for p in d['ports'] if p['name'] != 'left'] + [
        dict(id='p1', component=a.id, name='data', direction='out', artifact='data-v1'),
        dict(id='p2', component=b.id, name='left', direction='in', artifact='data-v1')]
    d['edges'][0].update(src_port='p1', dst_port='p2', artifact='data-v1', immediate=True)
    d['invocations'] = [dict(id='i1', component=b.id, method='transform', count=1, seconds=0.1),
                        dict(id='i2', component=b.id, method='transform', count=1, seconds=0.2)]
    return d, b


def test_hello_world_needs_no_ml_library():
    blocker = textwrap.dedent('''
        import sys
        class Block:
            def find_spec(self, name, path=None, target=None):
                if name.split('.')[0] in ('sklearn', 'torch', 'mlflow', 'xgboost', 'lightgbm', 'tensorflow', 'jax'):
                    raise ImportError('blocked: ' + name)
        sys.meta_path.insert(0, Block())
    ''')
    check = '\nassert "<canvas" in page and "described by hand" in page\n' \
            'assert not [m for m in sys.modules if m.split(".")[0] in ("sklearn", "torch", "mlflow", "xgboost")]\n' \
            'print("ok")\n'
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    r = subprocess.run([sys.executable, '-c', blocker + HELLO + check], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and r.stdout.strip() == 'ok', r.stderr[-2000:]


def test_declared_graph_draws_what_was_said_and_nothing_else():
    ns = {}
    exec(HELLO, ns)
    g = ns['g']
    F = g.to_factory()
    assert F.meta['mode'] == 'declared'
    assert [s.name for s in F.stations] == ['customers', 'clean', 'features', 'labels', 'gbm', 'scores']
    assert {(F.station_by_id(b.src).name, F.station_by_id(b.dst).name) for b in F.belts} == {
        ('customers', 'clean'), ('clean', 'features'), ('features', 'gbm'), ('labels', 'gbm'), ('gbm', 'scores')}
    assert {b.evidence for b in F.belts} == {'declared'} and not F.events
    gbm = F.station('gbm')
    assert gbm.role == 'model' and gbm.family == 'tree_ensemble' and gbm.params == {'n_estimators': 300}
    assert gbm.confidence == 1.0 and gbm.recognized_by == 'user'
    assert F.station('scores').role == 'output' and F.station('labels').params['kind'] == 'target'
    assert any(b.label == 'into X' for b in F.belts)


def test_rooms_loops_outside_services_and_json():
    g = fab.Graph('cv')
    data = g.input('table')
    cv = g.subgraph('cross-validation', role='search', inputs=data, loop={'kind': 'cv_folds', 'count': 5})
    fit = cv.step('fit', role='model', inputs=data)
    score = cv.step('score', role='metric', inputs=fit)
    store = g.external('feature store', inputs=score)
    g.output('report', inputs=store)
    doc = g.to_contract()
    assert fab.validate(doc) == []
    room = doc['containers'][0]
    assert room['component'] == cv.node.id and room['members'] == [fit.id, score.id] and room['loop']['count'] == 5
    F = fab.load(g.to_json())                               # exchanged as JSON and drawn
    assert F.station('fit').parent == F.groups[0].id and F.groups[0].loop == {'kind': 'cv_folds', 'count': 5}
    assert F.station('feature store').dessert['name'] == 'Supplier'
    assert '<canvas id="c">' in g.to_html()


def test_mistakes_are_reported_not_drawn():
    g = fab.Graph()
    a = g.input('a')
    with pytest.raises(ValueError, match='already exists'):
        g.input('a')
    other = fab.Graph().input('x')
    with pytest.raises(ValueError, match='another graph'):
        g.step('b', inputs=other)
    with pytest.raises(TypeError):
        g.step('c', inputs='a')
    b = g.step('b2', inputs=a)
    c = g.step('c2', inputs=b)
    g.connect(c, b)                                          # a cycle nobody said was intended
    with pytest.raises(fab.ContractError, match='closes a cycle'):
        g.to_contract()
    assert any('closes a cycle' in p for p in g.validate())


def test_intended_loops_and_unknown_roles():
    g = fab.Graph()
    a = g.input('a')
    b = g.step('refit', role='model', inputs=a)
    c = g.step('check', role='metric', inputs=b)
    g.connect(c, b, loop=True, label='retrain when drift')
    s = g.step('mystery', role='wizardry', inputs=c)
    assert g.validate() == []
    assert any('wizardry' in w for w in g.warnings)
    F = g.to_factory()
    assert F.station('mystery').role == 'unknown'
    assert json.loads(g.to_json())['edges'][-2]['loop'] is True
    assert s.name == 'mystery'


def test_a_rich_document_keeps_ports_artifacts_calls_loops_and_ids():
    d, b = _rich()
    assert fab.validate(d) == []
    one = _again(d)
    assert [i['id'] for i in one['invocations'] if i['component'] == b.id] == ['i1', 'i2']
    assert fab.load(d).station_by_id(b.id).calls['transform'] == {'count': 2, 'seconds': 0.3}   # the page: the sum


def test_a_declared_self_loop_stays_valid_after_load():
    d, b = _rich()
    loop = [e for e in d['edges'] if e['src'] == e['dst'] == b.id]
    assert loop and loop[0]['loop'] is True
    assert fab.validate(fab.load(d).to_contract()) == []


def test_graph_inputs_by_name_are_real_ports_and_outputs_can_be_named():
    g = fab.Graph('ports')
    a = g.input('features')
    t = g.input('labels', role='target')
    m = g.step('model', role='model', inputs={'X': a, 'y': t})
    g.step('report', inputs={'scores': m.out('scores'), 'model': m.out('fitted')})
    d = g.to_contract()
    assert fab.validate(d) == []
    ports = {(p['component'], p['name'], p['direction']) for p in d['ports']}
    assert {(m.id, 'X', 'in'), (m.id, 'y', 'in'), (m.id, 'scores', 'out'), (m.id, 'fitted', 'out')} <= ports
    pid = {p['id']: (p['component'], p['name']) for p in d['ports']}
    into_model = {pid[e['dst_port']][1] for e in d['edges'] if e['dst'] == m.id}
    assert into_model == {'X', 'y'}
    _again(d)


def test_graph_control_and_order_links():
    g = fab.Graph('links')
    a = g.step('optimizer', role='optimizer')
    b = g.step('net', role='model')
    c = g.step('export')
    g.connect(a, b, kind='control', label='updates weights')
    g.connect(b, c, kind='depends')
    d = g.to_contract()
    assert [e['kind'] for e in d['edges']] == ['control', 'depends']
    with pytest.raises(ValueError):
        g.connect(a, c, kind='teleport')
    _again(d)
