"""Adapters: built-in and third-party adapters, label-only and authoritative adapters, and failures that are
contained and reported while the page still draws."""



import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from caramelab import dessertfab as fab
from caramelab.dessertfab import _adapters as ad
from caramelab.dessertfab import _params as pa
from caramelab.dessertfab import adapters

from . import cases, helpers
from .thirdparty.toylib import ToyBoost
from .thirdparty.toylib_dessertfab import ToyAdapter

X = np.random.default_rng(1).normal(size=(30, 3))
y = X @ [1.0, -2.0, 0.5]


class Broken(adapters.Adapter):
    name = 'broken'
    capabilities = frozenset({'label', 'structure'})

    def matches(self, obj):
        return type(obj).__name__ == 'ToyBoost'

    def label(self, obj):
        return {'role': 'model'}

    def children(self, obj):
        raise RuntimeError('adapter bug')


class _FlowAdapter(adapters.Adapter):
    name = 'flowlabel'
    capabilities = frozenset({'label'})

    def matches(self, obj):
        return type(obj).__name__ == 'Flow'

    def label(self, obj):
        return {'role': 'model', 'family': 'other'}


@pytest.fixture
def clean_adapters():
    yield
    for n in ('flowlabel', 'flowowner'):
        adapters.unregister(n)


class _FlowOwner(_FlowAdapter):
    name = 'flowowner'
    authoritative = True


class Twin:
    def __init__(self):
        self.inner = cases.custom.Scaler()

    def predict(self, X):
        return X


class ChildrenFail(ad.Adapter):
    name = 'children_fail_test'
    capabilities = frozenset({'structure'})       # the protocol's name for children and loop

    def matches(self, o):
        return isinstance(o, Twin)

    def children(self, o):
        raise ValueError('synthetic')

    def loop(self, o):
        return {'kind': 'cv_folds', 'count': 3}


class LoopFail(ad.Adapter):
    name = 'loop_fail_test'
    capabilities = frozenset({'structure'})       # the protocol's name for children and loop

    def matches(self, o):
        return isinstance(o, Twin)

    def children(self, o):
        return [('inner', o.inner)], 'single'

    def loop(self, o):
        raise ValueError('synthetic')


class Thing:
    def fit(self, X):
        return self

    def predict(self, X):
        return X


def test_builtin_adapters_and_nothing_loaded_on_its_own():
    assert adapters.registered() == ['sklearn', 'torch', 'xgboost']


def test_builtin_sklearn_output_is_unchanged_by_the_move():
    pipe = Pipeline([('scale', StandardScaler()), ('ridge', Ridge(alpha=2.0))]).fit(X, y)
    F = fab.blueprint(pipe)
    assert [(s.name, s.role, s.recognized_by) for s in F.stations] == [
        ('Pipeline', 'pipeline', 'library:sklearn'), ('scale', 'scale', 'library:sklearn'),
        ('ridge', 'model', 'library:sklearn')]
    assert F.meta['adapters'] == {'used': ['sklearn'], 'errors': []}


@pytest.mark.recording
def test_a_third_party_adapter_explains_its_library():
    m = ToyBoost(n_stages=3).fit(X, y)
    assert fab.blueprint(m).stations[0].recognized_by != 'adapter:toylib'     # unknown before registering
    adapters.register(ToyAdapter())
    F = fab.blueprint(m)
    top = F.stations[0]
    assert (top.role, top.family, top.recognized_by) == ('model', 'ensemble', 'adapter:toylib')
    assert top.dessert == {'name': 'Toy oven'} and top.params['fitted_stages'] == 3
    # the adapter's structure; the source of ToyBoost is read too: its methods and their links
    # are added, so this checks the objects and the links the adapter declared
    objects = [s for s in F.stations if s.kind == 'object']
    declared = [b for b in F.belts if b.found_by != 'source']
    assert [s.name for s in objects[1:]] == ['stage0', 'stage1', 'stage2']
    assert {(F.station_by_id(b.src).name, F.station_by_id(b.dst).name) for b in declared} == \
        {('stage0', 'stage1'), ('stage1', 'stage2')}
    assert {b.evidence for b in declared} == {'declared'}
    with fab.experimental.record() as rec:
        plain = ToyBoost().fit(X, y).predict(X)
    assert rec.factory.station('ToyBoost').recognized_by == 'adapter:toylib'
    assert 'toylib' in rec.factory.meta['coverage']['adapters']
    np.testing.assert_allclose(plain, m.predict(X))


def test_a_failing_adapter_is_reported_and_the_page_still_draws():
    adapters.register(Broken())
    m = ToyBoost().fit(X, y)
    F = fab.blueprint(m)
    errs = F.meta['adapters']['errors']
    assert len(errs) == 1 and errs[0]['adapter'] == 'broken' and 'adapter bug' in errs[0]['error']
    assert F.stations[0].recognized_by == 'adapter:broken'          # its label still works
    assert [s.name for s in F.stations[1:] if s.kind == 'object'] == \
        ['stages[0]', 'stages[1]', 'stages[2]']                    # generic reading instead (methods of the stages,
                                                                     # read from this file's source, also listed)
    assert '<canvas id="c">' in F.to_html()
    assert fab.blueprint(m).meta['adapters']['errors'] == []         # switched off for that type: not retried


def test_label_only_register_adapter_still_works():
    fab.register_adapter(lambda o: type(o).__name__ == 'ToyBoost', {'role': 'combine', 'name': 'Toy'}, 'toy-label')
    F = fab.blueprint(ToyBoost().fit(X, y))
    assert (F.stations[0].role, F.stations[0].recognized_by, F.stations[0].name) == ('combine', 'adapter:toy-label', 'Toy')
    with pytest.raises(ValueError):
        fab.register_adapter(lambda o: True, {'role': 'wizard'}, 'bad')
    with pytest.raises(ValueError):
        class Odd(adapters.Adapter):
            capabilities = frozenset({'teleport'})
        adapters.register(Odd())


def test_installed_adapters_load_only_when_asked(monkeypatch):
    class EP:
        name = 'toylib'

        def load(self):
            return ToyAdapter
    seen = []

    def entry_points(group):
        seen.append(group)
        return [EP()] if group == adapters.GROUP else []
    monkeypatch.setattr('importlib.metadata.entry_points', entry_points)
    assert adapters.discover() == ['toylib'] and 'toylib' not in adapters.registered()
    assert adapters.discover(load=True) == ['toylib'] and adapters.registered()[0] == 'toylib'
    assert seen == [adapters.GROUP, adapters.GROUP]


def test_an_adapter_labels_and_the_source_is_still_read(clean_adapters):
    adapters.register(_FlowAdapter())
    d = helpers.doc(cases.basics.Flow())
    root = helpers.comp(d, 'Flow', 'object')
    assert root['recognized_by'] == 'adapter:flowlabel' and root['inventory'] == 'complete'
    assert any(c['name'] == 'predict' for c in d['components'])


def test_an_authoritative_adapter_replaces_source_reading(clean_adapters):
    full = helpers.doc(cases.basics.Flow())
    adapters.register(_FlowOwner())
    d = helpers.doc(cases.basics.Flow())
    assert helpers.comp(d, 'Flow', 'object')['inventory'] == 'adapter'
    assert not any(c['kind'] == 'method' for c in d['components'])
    c = fab.compare(full, d)
    assert not [x for x in c.changes if x['change'] == 'removed']


def test_a_failing_children_callback_leaves_the_loop_callback_working():
    ad.register(ChildrenFail())
    try:
        F = fab.blueprint(Twin())
    finally:
        ad.unregister('children_fail_test')
    assert any(g.loop == {'kind': 'cv_folds', 'count': 3} for g in F.groups)


def test_a_failing_loop_callback_leaves_the_children_callback_working():
    ad.register(LoopFail())
    try:
        F = fab.blueprint(Twin())
    finally:
        ad.unregister('loop_fail_test')
    assert any(s.name == 'inner' for s in F.stations)


def test_a_failing_label_adapter_falls_back_to_the_next_one():
    class BadLabel(ad.Adapter):
        name = 'bad_label'
        capabilities = frozenset({'label'})

        def matches(self, o):
            return isinstance(o, Thing)

        def label(self, o):
            raise ValueError('synthetic')

    class GoodLabel(ad.Adapter):
        name = 'good_label'
        capabilities = frozenset({'label'})

        def matches(self, o):
            return isinstance(o, Thing)

        def label(self, o):
            return {'role': 'encode', 'family': 'custom'}

    ad.register(BadLabel())
    ad.register(GoodLabel())
    try:
        s = fab.blueprint(Thing()).stations[0]
        assert (s.role, s.recognized_by) == ('encode', 'adapter:good_label')
        assert any(e['adapter'] == 'bad_label' and e['capability'] == 'label' for e in ad.errors())
    finally:
        ad.unregister('bad_label')
        ad.unregister('good_label')


def test_a_failing_data_adapter_is_asked_once_and_the_error_is_recorded():
    class BadData(ad.Adapter):
        name = 'bad_data'
        capabilities = frozenset({'data'})
        data_types = ((__name__, 'Thing'),)

        def __init__(self):
            self.calls = 0

        def matches(self, o):
            return isinstance(o, Thing)

        def data(self, o):
            self.calls += 1
            raise ValueError('synthetic')

    bad = ad.register(BadData())
    try:
        before = len(ad.errors())
        v = Thing()
        pa.describe_data(v)
        pa.describe_data(v)
        assert bad.calls == 1
        assert [e['capability'] for e in ad.errors()[before:]] == ['data']
    finally:
        ad.unregister('bad_data')


@pytest.mark.parametrize('capability,returned', [('settings', ['unexpected payload']), ('label', 'model'),
                                                 ('structure', 42)])
def test_an_adapter_returning_the_wrong_type_is_contained(capability, returned):
    class Wrong(ad.Adapter):
        name = 'wrong'
        capabilities = frozenset({capability})

        def matches(self, o):
            return isinstance(o, Thing)

        def settings(self, o):
            return returned

        def label(self, o):
            return returned

        def children(self, o):
            return returned

    ad.register(Wrong())
    try:
        before = len(ad.errors())
        F = fab.blueprint(Thing())
        assert F.stations and any(e['adapter'] == 'wrong' for e in ad.errors()[before:])
    finally:
        ad.unregister('wrong')


def test_a_plugin_that_fails_to_load_is_recorded(monkeypatch):
    class EP:
        name = 'broken'

        def load(self):
            raise ImportError('synthetic')

    monkeypatch.setattr('importlib.metadata.entry_points', lambda group: [EP()])
    before = len(ad.errors())
    assert ad.discover(load=True) == ['broken']
    assert [e['adapter'] for e in ad.errors()[before:]] == ['broken']
    assert 'broken' not in ad.registered()
