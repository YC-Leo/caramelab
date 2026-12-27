"""Blueprints read without running anything: custom classes and functions, their methods, helpers, docstrings,
settings and source locations; scikit-learn pipelines; stages, architecture blocks and partial pipelines; installed
packages kept closed; the same document in any process."""


import importlib
import importlib.util
import inspect
import json
import os
import pathlib
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import StackingRegressor, VotingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import caramelab.dessertfab as fab
from caramelab.affogato import Affogato
from caramelab.dessertfab import _files

from . import cases, helpers
from .caramelab_runs import make_series


def _short(key):
    """'pkg.mod.StackModel/scaler#fit' -> 'scaler#fit'; 'pkg.mod.StackModel#fit' -> 'StackModel#fit';
    'pkg.mod.clean' -> 'clean'."""
    last = key.rsplit('/', 1)[-1]
    owner, _, method = last.partition('#')
    if '/' not in key:
        owner = owner.rsplit('.', 1)[-1]
    return owner + ('#' + method if method else '')


def _edges(d, kind=None):
    name = {c['id']: _short(c['key']) for c in d['components']}
    return {(name[e['src']], name[e['dst']], e['kind'], e['evidence'])
            for e in d['edges'] if kind is None or e['kind'] == kind}


def _by_key_end(d, end):
    hits = [c for c in d['components'] if c.get('key', '').endswith(end)]
    assert len(hits) == 1, (end, [c.get('key') for c in d['components']])
    return hits[0]


def _sk_cases():
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(40, 3)), rng.normal(size=40)
    yc = (y > 0).astype(int)
    return {
        'pipeline_unfitted': (Pipeline([('scale', StandardScaler()), ('ridge', Ridge())]), False),
        'pipeline_fitted': (Pipeline([('scale', StandardScaler()), ('ridge', Ridge())]).fit(X, y), True),
        'feature_union': (Pipeline([('features', FeatureUnion([('scale', StandardScaler()),
                                                                 ('poly', PolynomialFeatures())])),
                                    ('ridge', Ridge())]), False),
        'column_transformer': (Pipeline([('cols', ColumnTransformer([('num', StandardScaler(), [0, 1]),
                                                                       ('cat', OneHotEncoder(), [2])])),
                                         ('ridge', Ridge())]), False),
        'grid_search': (GridSearchCV(Pipeline([('scale', StandardScaler()), ('ridge', Ridge())]),
                                     {'ridge__alpha': [0.1, 1.0]}, cv=3), False),
        'stacking': (StackingRegressor([('a', Ridge()), ('b', Ridge(alpha=5.0))], final_estimator=Ridge()), False),
        'voting': (VotingClassifier([('lr', LogisticRegression()), ('tree', DecisionTreeClassifier())])
                   .fit(X, yc), True),
    }


def _blueprint_json_in_a_new_process(seed):
    code = textwrap.dedent('''
        import sys
        sys.path.insert(0, %r)
        from tests.dessertfab import cases
        from caramelab import dessertfab as fab
        print(fab.blueprint(cases.custom.StackModel()).to_json(contract=True))
    ''' % str(pathlib.Path(__file__).resolve().parents[2]))
    env = dict(os.environ, PYTHONHASHSEED=str(seed))
    out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300, env=env)
    assert out.returncode == 0, out.stderr
    return out.stdout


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


def _arch(d):
    a = d['meta']['architecture']
    return {b['name']: (b['stages'], len(b['members'])) for b in a['blocks']}


def test_blueprint_without_running():
    pipe = Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(C=0.5))])
    F = fab.blueprint(pipe)
    assert [s.name for s in F.stations] == ['Pipeline', 'scaler', 'clf']
    assert [s.role for s in F.stations] == ['pipeline', 'scale', 'model']
    assert F.station('clf').changed == ['C'] and F.station('clf').params['C'] == 0.5
    assert (F.belts[0].src, F.belts[0].dst) == (F.station('scaler').id, F.station('clf').id)
    data = json.loads(F.to_json(contract=False))           # the older format, on request
    assert data['format'].startswith('dessertfab') and len(data['stations']) == 3


def test_blueprint_private_parts_and_wrappers():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        F = fab.blueprint(Affogato().fit(make_series(days=120)))
    assert F.stations[0].role == 'model'                       # private engine parts don't make it an ensemble
    assert F.station('_est') is not None                       # ... but the structure view still lists them
    assert F.find('LeadSwitchForecaster')[0].role == 'route'
    wrapper = F.find('ResidualQuantileForecaster')[0]           # wraps one model: an honest guess, not a claim
    assert wrapper.confidence <= 0.5


def test_changed_settings_of_keyword_configured_models():
    from caramelab.crepe import Crepe
    from caramelab.dessertfab._params import read_params

    class Configured:                                          # settings arrive through **params, like a preset API
        def __init__(self, preset='a', **params):
            self.preset, self.params = preset, {'alpha': 1.0, **params}

        def get_params(self, deep=True):
            return {'preset': self.preset, **self.params}

    # Defaults of **params settings are found by building an object only for classes listed in safe_to_build; by
    # default those settings are reported as unknown.
    from caramelab.dessertfab._params import read_settings
    ok = (Configured, Affogato, Crepe)
    assert read_params(Configured(), ok)[1] == []
    assert read_params(Configured(alpha=2.0), ok)[1] == ['alpha']
    assert read_params(Affogato(annual_memory='force', annual_magnitude_weight=.3, annual_shape_weight=.3), ok)[1] == \
        ['annual_memory', 'annual_magnitude_weight', 'annual_shape_weight']
    assert read_params(Crepe(target_resolution='auto'), ok)[1] == ['target_resolution']
    assert read_params(Affogato(), ok)[1] == []
    _, changed, unknown = read_settings(Crepe(target_resolution='auto'))
    assert changed == [] and 'target_resolution' in unknown and 'preset' not in unknown


def test_methods_and_helpers_of_custom_code_are_found_in_the_source():
    cases.custom.TOUCHED.clear()
    d = helpers.doc(cases.custom.StackModel())
    assert cases.custom.TOUCHED == []
    keys = [c['key'] for c in d['components']]
    for end in ('StackModel', 'StackModel#fit', 'StackModel#predict', 'StackModel#score', 'StackModel#_features',
                'custom.clean', 'custom.clip', 'scaler', 'scaler#fit', 'scaler#transform',
                'model'):
        assert any(k.endswith(end) for k in keys), (end, keys)
    assert not any(k.endswith('#__init__') or k.endswith('#__len__') for k in keys)


def test_calls_read_from_the_source_with_honest_evidence():
    d = helpers.doc(cases.custom.StackModel())
    calls = _edges(d, 'call')
    assert ('StackModel#predict', 'StackModel#_features', 'call', 'inferred') in calls
    assert ('StackModel#fit', 'StackModel#_features', 'call', 'inferred') in calls
    assert ('StackModel#predict', 'clip', 'call', 'potential') in calls      # under `if`
    assert ('StackModel#_features', 'clean', 'call', 'inferred') in calls
    assert ('StackModel#_features', 'scaler#fit', 'call', 'potential') in calls              # under `if fit`
    assert ('StackModel#_features', 'scaler#transform', 'call', 'inferred') in calls
    assert ('StackModel#predict', 'model', 'call', 'inferred') in calls                      # self.model.predict
    assert ('StackModel#score', 'StackModel#predict', 'call', 'inferred') in calls
    assert all(e['source'] == 'source' and e['evidence'] in ('inferred', 'potential')
               for e in d['edges'] if e['kind'] == 'call')                              # never 'observed'


def test_data_between_calls_is_read_from_assignments():
    d = helpers.doc(cases.custom.StackModel())
    data = _edges(d, 'data')
    assert ('clean', 'scaler#transform', 'data', 'inferred') in data       # C = clean(X); transform(C)
    assert ('clean', 'scaler#fit', 'data', 'potential') in data
    assert ('StackModel#_features', 'model', 'data', 'inferred') in data                    # Z = self._features(X)
    assert ('model', 'clip', 'data', 'potential') in data


def test_real_docstrings_and_source_locations():
    d = helpers.doc(cases.custom.StackModel())
    pred = _by_key_end(d, 'StackModel#predict')
    assert pred['doc']['summary'] == 'Predict from new rows.' and pred['doc']['inherited'] is False
    lines, start = inspect.getsourcelines(cases.custom.StackModel.predict)
    assert pred['code']['start'] == start and pred['code']['end'] == start + len(lines) - 1
    assert pred['code']['path'].endswith('custom.py') and not os.path.isabs(pred['code']['path'])
    assert len(pred['code']['fingerprint']) == 64
    assert _by_key_end(d, 'StackModel#score')['doc'] is None                    # no docstring: none invented
    assert _by_key_end(d, 'custom.clean')['doc']['summary'] == 'Replace missing values with zeros.'
    root = _by_key_end(d, 'StackModel')
    assert root['doc']['summary'] == 'Clean, scale, then a ridge regression; optionally clip the predictions.'
    ridge = _by_key_end(d, 'model')
    assert ridge['doc']['summary'].startswith('Linear least squares with l2 regularization')   # the library's own
    assert ridge.get('code') is None or ridge['code'].get('path') is None   # library files are not shown as paths


def test_stages_come_from_method_names_and_callers():
    d = helpers.doc(cases.custom.StackModel())
    stages = {_short(c['key']): c.get('stages') for c in d['components']}
    assert stages['StackModel#fit'] == ['training'] and stages['StackModel#predict'] == ['inference']
    assert stages['StackModel#score'] == ['evaluation']
    assert stages['StackModel#_features'] == ['inference', 'training']            # called from both
    assert stages['clip'] == ['inference']
    assert stages['StackModel#explain'] == []                                     # not a known stage: unknown


def test_what_cannot_be_read_is_reported_not_guessed():
    d = helpers.doc(cases.custom.StackModel())
    exp = _by_key_end(d, 'StackModel#explain')
    assert any('getattr' in u for u in exp['unresolved'])
    assert not any(e['src'] == exp['id'] and e['kind'] == 'call' for e in d['edges'])
    assert d['coverage']['unresolved_calls'] >= 1


def test_settings_of_custom_code_are_read_without_running_it():
    cases.custom.TOUCHED.clear()
    d = helpers.doc(cases.custom.StackModel(alpha=3.0))
    root = _by_key_end(d, 'StackModel')
    assert root['settings']['alpha'] == 3.0 and root['settings']['notes'] == '<Notes>'
    assert root['settings']['payload'] == '<Shapey>' and 'alpha' in root['changed']
    assert cases.custom.TOUCHED == []


def test_code_without_source_is_opaque_not_invented():
    ns = {}
    exec(textwrap.dedent('''
        class Hidden:
            """Made by exec: no source file."""
            def fit(self, X, y):
                return self
            def predict(self, X):
                return helper(X)
        def helper(X):
            return X
    '''), ns)
    d = helpers.doc(ns['Hidden']())
    root = d['components'][0]
    assert root['opaque'] is True and root.get('code') is None
    assert root['doc']['summary'] == 'Made by exec: no source file.'
    assert [e for e in d['edges'] if e['kind'] == 'call'] == []
    assert d['coverage']['opaque'] >= 1


def test_source_reading_can_be_switched_off():
    d = helpers.doc(cases.custom.StackModel(), source=False)
    assert not any('#' in c['key'] for c in d['components'])
    assert all(e['kind'] != 'call' for e in d['edges'])


@pytest.mark.parametrize('case', sorted(_sk_cases()))
def test_common_sklearn_configurations(case):
    model, fitted = _sk_cases()[case]
    d = helpers.doc(model)
    root = d['components'][0]
    assert root['fitted'] is fitted
    assert all(e['source'] in ('structure', 'source') for e in d['edges'])
    assert all(c['key'] for c in d['components']) and len({c['key'] for c in d['components']}) == len(d['components'])
    assert root['doc'] and root['doc']['summary']


def test_pipeline_order_and_containment():
    d = helpers.doc(Pipeline([('scale', StandardScaler()), ('ridge', Ridge())]))
    keys = {c['id']: c['key'] for c in d['components']}
    pairs = [(keys[e['src']], keys[e['dst']]) for e in d['edges'] if e['kind'] == 'data']
    assert pairs == [('sklearn.pipeline.Pipeline/scale', 'sklearn.pipeline.Pipeline/ridge')]
    assert all(e['source'] == 'structure' and e['evidence'] == 'declared' for e in d['edges'])


def test_the_same_model_gives_the_same_document_in_any_process():
    a, b = _blueprint_json_in_a_new_process(1), _blueprint_json_in_a_new_process(2)
    assert a == b
    assert 'created' not in json.loads(a)['meta']


def test_a_bare_function_is_read_from_its_source():
    d = helpers.doc(cases.basics.model_fn)
    root = helpers.comp(d, 'model_fn')
    assert root['kind'] == 'function' and root['doc']['summary'].startswith('Standalone custom model')
    assert root['code']['fingerprint'] and root['inventory'] == 'complete'
    assert {('model_fn', 'a', 'call', 'inferred'), ('model_fn', 'c', 'call', 'inferred')} <= helpers.edges(d, kind='call')
    assert ('a', 'c', 'data', 'inferred') in helpers.edges(d, kind='data')


def test_calls_that_are_not_followed_are_listed():
    d = helpers.doc(cases.basics.Flow())
    notes = {c['name']: ' '.join(c.get('unresolved') or []) for c in d['components']}
    assert 'GLOBAL' in notes['global_obj']           # a method of a module-level object: not followed
    assert 'inside' in notes['closure']              # a function defined inside: not drawn separately
    cov = d['coverage']                              # the contract keeps coverage at the top level
    assert cov['not_followed'] >= 2


def test_fitted_state_is_conservative():
    x, y = np.arange(6.).reshape(3, 2), np.arange(3.)
    d = helpers.doc(Pipeline([('scale', StandardScaler()), ('ridge', Ridge().fit(x, y))]))
    f = {c['name']: c['fitted'] for c in d['components']}
    assert f == {'Pipeline': 'partial', 'scale': False, 'ridge': True}
    assert helpers.comp(helpers.doc(cases.basics.Flow()), 'Flow', 'object')['fitted'] is None      # no reliable convention
    assert helpers.comp(helpers.doc(DummyRegressor()), 'DummyRegressor')['fitted'] is False


def test_identities_can_be_given_without_changing_the_code():
    d = helpers.doc(cases.basics.Staged(), labels={'Staged#fit': {'id': 'training-entry'}})
    assert helpers.comp(d, 'fit')['identity'] == 'training-entry'
    assert helpers.comp(d, 'predict').get('identity') is None


def test_a_blueprint_does_not_say_anything_ran():
    d = helpers.doc(Pipeline([('scale', StandardScaler()), ('ridge', Ridge())]))
    assert all(c['ran'] is None for c in d['components'])


def test_architecture_groups_entries_helpers_and_shared_steps():
    d = helpers.doc(cases.basics.Staged())
    arch = d['meta']['architecture']
    blocks = {b['name']: b for b in arch['blocks']}
    n = helpers.names(d)
    members = {k: sorted(n[i] for i in b['members']) for k, b in blocks.items()}
    assert members['fit'] == ['_fit_only', 'b', 'fit']
    assert members['predict'] == ['c', 'predict']
    shared = [k for k in blocks if 'shared_prep' in members[k]][0]
    assert members[shared] == ['a', 'shared_prep']
    assert blocks[shared]['by'] == 'shared' and set(blocks[shared]['entries']) == {'fit', 'predict'}
    assert blocks['fit']['stages'] == ['training'] and blocks['predict']['stages'] == ['inference']
    assert any('_post' in m for m in members.values())                    # not reached from an entry: still listed


def test_declared_blocks_and_stages_win():
    d = helpers.doc(cases.basics.Staged(), labels={'shared_prep': {'block': 'Preparation', 'stage': 'transform'}})
    blocks = {b['name']: b for b in d['meta']['architecture']['blocks']}
    assert 'Preparation' in blocks and blocks['Preparation']['by'] == 'declared'
    assert helpers.comp(d, 'shared_prep')['stages'] == ['transform']


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_the_overview_draws_blocks_not_every_method(tmp_path):
    page = tmp_path / 'p.html'
    fab.blueprint(cases.basics.Staged()).to_html(page)
    out = subprocess.run([helpers.NODE, helpers.HARNESS, str(page), '3', '?detail=1'], capture_output=True, text=True, timeout=60)
    got = json.loads(out.stdout)
    assert got['error'] is None
    names = {x.get('name') for x in got['nodes']}
    assert {'fit', 'predict'} <= names and 'shared_prep' not in names and '_fit_only' not in names
    assert any(x.get('kind') == 'block' for x in got['nodes'])


def test_source_paths_are_the_real_files(tmp_path):
    f = tmp_path / 'real_file_name.py'
    f.write_text('def g(x):\n    """Real."""\n    return x\nclass M:\n    def run(self, x):\n        return g(x)\n')
    spec = importlib.util.spec_from_file_location('aliased_module', f)
    m = importlib.util.module_from_spec(spec)
    sys.modules['aliased_module'] = m
    spec.loader.exec_module(m)
    d = helpers.doc(m.M())
    assert helpers.comp(d, 'run')['code']['path'].endswith('real_file_name.py')
    assert str(tmp_path) not in json.dumps(d)                    # never the absolute path on this machine


def test_decorated_functions_point_at_their_own_source():
    src = 'import functools\n'
    m = _module('r5_deco', src + textwrap.dedent('''
        def deco(fn):
            @functools.wraps(fn)
            def wrapper(*a, **k):
                return fn(*a, **k)
            return wrapper
        @deco
        def helper(x):
            """Decorated helper."""
            return x
        class M:
            def run(self, x):
                return helper(x)
    '''))
    h = helpers.comp(helpers.doc(m.M()), 'helper')
    assert h['doc']['summary'] == 'Decorated helper.' and h['code']['decorated'] is True
    assert h['code']['start'] > 1


def test_owner_docs_can_be_left_out():
    d = helpers.doc(cases.basics.Flow(), docs=False)
    assert all(c.get('doc') is None for c in d['components'])


def test_inherited_methods_name_where_they_are_defined():
    d = helpers.doc(cases.basics.Child())
    fit = helpers.comp(d, 'fit')
    assert fit['code']['defined_in'].endswith('Base') and fit['doc']['summary'] == 'Inherited fit.'


@pytest.mark.parametrize('obj, blocks, edges', [
    (cases.partial.TrainOnly(), {'fit': (['training'], 3)}, 3),
    (cases.partial.InferOnly(), {'predict': (['inference'], 3)}, 3),
    (cases.partial.Unconventional(), {'assemble': ([], 3)}, 3),
    (cases.partial.feature_step, {'feature_step': ([], 2)}, 1),
    (cases.partial.objective, {'objective': ([], 2)}, 1),
    (cases.partial.postprocess, {'postprocess': ([], 2)}, 1),
    (cases.partial.prepare, {'prepare': ([], 1)}, 0),
], ids=['training-only', 'inference-only', 'unnamed-method', 'feature', 'objective', 'postprocess', 'single-function'])
def test_partial_pipelines_are_drawn_without_inventing_stages(obj, blocks, edges):
    d = helpers.doc(obj)
    assert _arch(d) == blocks
    assert len(d['edges']) == edges
    cov = d['coverage']
    assert not (cov.get('unresolved_calls') or cov.get('not_followed') or cov.get('opaque') or cov.get('limited'))
    stages = {s for c in d['components'] for s in c.get('stages') or ()}
    assert stages <= {'training', 'inference'} and not ({'training', 'inference'} <= stages)
    fab.blueprint(obj).to_html()


def test_a_local_module_named_like_an_installed_distribution_is_the_users(tmp_path, monkeypatch):
    pkg = tmp_path / 'collide_pkg'
    pkg.mkdir()
    (pkg / '__init__.py').write_text('class Local:\n    def predict(self, X):\n        return X\n')
    monkeypatch.syspath_prepend(str(tmp_path))
    real = importlib.metadata.packages_distributions

    def fake():
        d = dict(real())
        d['collide_pkg'] = ['some-unrelated-dist']     # an installed distribution advertising the same top-level name
        return d
    monkeypatch.setattr(importlib.metadata, 'packages_distributions', fake)
    for name in ('_installed', '_owned'):
        if hasattr(_files, name):
            monkeypatch.setattr(_files, name, None)
    for name in ('_modules', '_real'):
        if hasattr(_files, name):
            monkeypatch.setattr(_files, name, {})
    mod = importlib.import_module('collide_pkg')
    try:
        assert _files.is_user_file(mod.__file__)
        assert not _files.is_library_type(mod.Local)
    finally:
        sys.modules.pop('collide_pkg', None)


def test_an_installed_library_file_is_still_a_library():
    import sklearn.linear_model
    assert not _files.is_user_file(sklearn.linear_model.__file__)
    assert _files.is_library_type(sklearn.linear_model.Ridge)
    assert not _files.is_user_file(json.__file__)
