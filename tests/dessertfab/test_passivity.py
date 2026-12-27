"""Reading never runs the user's code: no property, attribute hook, metaclass hook, protocol method, repr,
equality or constructor of the user's classes runs while a blueprint is made, saved, drawn or compared."""


import sys

import numpy as np
import pytest
from sklearn.linear_model import Ridge

import caramelab.dessertfab as fab
from caramelab.dessertfab import _params as pa
from caramelab.dessertfab._params import read_params

from . import cases, helpers


class Counted:
    built = 0

    def __init__(self, **params):
        type(self).built += 1
        self.bias = float(np.random.random())
        self.params = params

    def get_params(self, deep=False):
        return self.params

    def predict(self, X):
        return X + self.bias


class Configured:                                              # settings arrive through **params, like a preset API
    def __init__(self, preset='a', **params):
        self.preset, self.params = preset, {'alpha': 1.0, **params}

    def get_params(self, deep=True):
        return {'preset': self.preset, **self.params}


def _phases(obj):
    """Callbacks recorded in each phase, separately."""
    out = {}
    cases.HITS.clear()
    F = fab.blueprint(obj)
    out['blueprint'] = cases.HITS[:]
    for phase, run in [('json', F.to_json), ('contract', F.to_contract), ('html', F.to_html),
                       ('compare', lambda: fab.compare(F, F).to_html()),
                       ('compare-new', lambda: fab.compare(F, fab.blueprint(type(obj)())).to_html())]:
        cases.HITS.clear()
        run()
        out[phase] = cases.HITS[:]
    return out, F


def _settings(d, name):
    [c] = [c for c in d['components'] if c['name'] == name]
    return c.get('settings') or {}


class ListWithSideEffect(list):
    def __len__(self):
        cases.custom.TOUCHED.append('len')
        return super().__len__()


class DictWithSideEffect(dict):
    def __len__(self):
        cases.custom.TOUCHED.append('dict.len')
        return super().__len__()

    def items(self):
        cases.custom.TOUCHED.append('dict.items')
        return super().items()

    def __iter__(self):
        cases.custom.TOUCHED.append('dict.iter')
        return super().__iter__()


class TupleWithSideEffect(tuple):
    def __len__(self):
        cases.custom.TOUCHED.append('tuple.len')
        return super().__len__()


class Holder:
    """Holds custom containers as settings and as places where models could be."""

    def __init__(self, a=None, b=None, c=None):
        self.a, self.b, self.c = a, b, c

    def predict(self, X):
        return X


class SideEffectParams:
    def __init__(self):
        self.bias = 0

    def get_params(self, deep=False):
        self.bias += 1
        return {'bias': self.bias}

    def predict(self, v):
        return v + self.bias


class Payload:
    def __init__(self):
        self.shape = (3,)
        self.count = 0

    @property
    def dtype(self):
        self.count += 1
        return 'float64'


x = np.arange(6.0)


def test_blueprint_builds_no_extra_objects():
    class Fresh(Counted):
        pass

    np.random.seed(7)
    m = Fresh()
    expected = np.random.random()
    np.random.seed(7)
    m = Fresh()
    before = Fresh.built
    fab.blueprint(m)
    assert Fresh.built == before and np.random.random() == expected


def test_keyword_defaults_are_unknown_unless_building_is_allowed():
    params, changed = read_params(Configured(preset='b', alpha=2.0))
    assert changed == ['preset']                              # its default is in the signature
    assert params['alpha'] == 2.0
    F = fab.blueprint(Configured(alpha=2.0))
    assert F.stations[0].defaults_unknown == ['alpha'] and F.stations[0].changed == []
    F = fab.blueprint(Configured(alpha=2.0), safe_to_build=[Configured])
    assert F.stations[0].changed == ['alpha'] and F.stations[0].defaults_unknown == []


@pytest.mark.parametrize('obj', [cases.hooks.DictPropertyTrap(), cases.hooks.MetaTrap(), cases.hooks.ClassTrap(),
                                 cases.hooks.UsesProxy()],
                         ids=['dict-property', 'metaclass-hook', 'class-property', 'global-proxy'])
def test_no_descriptor_metaclass_or_proxy_hook_runs(obj):
    cases.HITS.clear()
    d = fab.blueprint(obj).to_contract()
    assert cases.HITS == []
    assert fab.validate(d) == []
    fab.blueprint(obj).to_html()
    assert cases.HITS == []


def test_an_object_that_cannot_be_read_passively_is_opaque_not_guessed():
    cases.HITS.clear()
    d = helpers.doc(cases.hooks.DictPropertyTrap())
    root = d['components'][0]
    assert root['opaque'] is True and root['settings'] == {}
    assert root['inventory'] == 'opaque'
    assert cases.HITS == []


def test_dict_keys_of_user_classes_are_not_formatted():
    d = helpers.doc(cases.hooks.KeyedParts())
    assert cases.HITS == []
    names = sorted(c['name'] for c in d['components'] if c['kind'] == 'object')
    assert "parts['plain']" in names                       # an exact str key is shown
    assert not any('key' in n and 'plain' not in n and '<' not in n for n in names), names
    root = d['components'][0]
    assert any('key' in str(u).lower() for u in root['unresolved']), root['unresolved']   # says why, by type name


def test_dict_keys_are_named_the_same_in_every_process():
    a, b = (sorted(c['name'] for c in helpers.doc(cases.hooks.KeyedParts())['components']) for _ in range(2))
    assert a == b and not any('0x' in n for n in a)


def test_sets_of_user_objects_are_not_sorted_or_formatted():
    d = helpers.doc(cases.hooks.uses_sets)
    assert cases.HITS == []
    code = d['components'][0]['code']
    assert code['constants'] == {'PLAIN_SET': [3, 'a', 'b']}           # inert members: kept, in a stable order
    assert sorted(code['external']) == ['NESTED', 'SET_OF_OBJECTS', 'SET_OF_TRAP_STR']


def test_reading_objects_and_constants_with_hooked_types_runs_nothing():
    for obj in (cases.metaclass_hooks.uses_odd_constants, cases.metaclass_hooks.HoldsOddValues()):
        F = fab.blueprint(obj)
        F.to_json()
        F.to_json(contract=False)
        F.to_html()
        fab.compare(F, F).to_json()
    assert cases.HITS == []


@pytest.mark.parametrize('make', [cases.metaclass_hooks.Holder, cases.metaclass_hooks.Nested],
                         ids=['constructor-setting', 'nested-values'])
def test_no_callbacks_in_any_phase(make):
    hits, F = _phases(make())
    assert hits == {p: [] for p in hits}
    assert fab.validate(F.to_contract()) == []


SHOWN = {   # how a stored setting is shown: exact values, and texts the settings must contain
    'hooked-setting': (lambda: cases.metaclass_hooks.Holder(), 'Holder', {'value': '<Odd>', 'alpha': 1.0}, ()),
    'hooked-nested': (lambda: cases.metaclass_hooks.Nested(), 'Nested', {}, ('Odd', 'alpha')),
    'hooked-class-and-self-hooked': (
        lambda: cases.metaclass_hooks.Nested(items=[], pair=(), table={}, deep={}, wrapped=None), 'Nested', {},
        ('Odd', 'SelfHooked')),
    'ordinary': (lambda: cases.metaclass_hooks.Ordinary(alpha=2.0, name='n', steps=(1, 3)), 'Ordinary',
                 {'alpha': 2.0, 'name': 'n', 'steps': '(1, 3)', 'opts': "{'depth': 3}", 'helper': '<PlainHelper>'}, ()),
    'library': (lambda: Ridge(alpha=2.0), 'Ridge', {'alpha': 2.0}, ()),
}


@pytest.mark.parametrize('case', list(SHOWN))
def test_how_settings_are_shown(case):
    make, name, exact, contains = SHOWN[case]
    s = _settings(fab.blueprint(make()).to_contract(), name)
    assert {k: s.get(k) for k in exact} == exact, s
    assert all(t in repr(s) for t in contains), s
    assert cases.HITS == []


def test_blueprint_runs_no_protocol_method_of_a_custom_container():
    cases.custom.TOUCHED.clear()
    h = Holder(ListWithSideEffect([cases.custom.Scaler(), 2]), DictWithSideEffect(m=cases.custom.Scaler()),
               TupleWithSideEffect((1, 2)))
    F = fab.blueprint(h)
    F.to_contract()
    F.to_html()
    assert cases.custom.TOUCHED == []
    s = F.stations[0]
    assert s.params['a'] == '<ListWithSideEffect>' and s.params['b'] == '<DictWithSideEffect>'
    assert s.params['c'] == '<TupleWithSideEffect>'


def test_blueprint_runs_none_of_the_fixture_code():
    cases.custom.TOUCHED.clear()
    F = fab.blueprint(cases.custom.StackModel())
    F.to_contract()
    F.to_html()
    assert cases.custom.TOUCHED == []          # no method, protocol, property or __getattr__ of the user's classes ran


def test_blueprint_runs_no_code_from_the_model_files(tmp_path):
    """A profiler sees every Python call: none may come from the files defining the model."""
    model = cases.custom.StackModel()
    seen = []

    def prof(frame, event, arg):
        if event == 'call' and frame.f_code.co_filename == cases.custom.__file__:
            seen.append(frame.f_code.co_name)
    sys.setprofile(prof)
    try:
        F = fab.blueprint(model)
    finally:
        sys.setprofile(None)
    assert seen == [] and F.stations


def test_settings_are_still_read_passively():
    m = SideEffectParams()
    F = fab.blueprint(m)
    assert F.stations[0].params.get('bias') == 0 and m.bias == 0


def test_is_data_reads_no_property():
    v = Payload()
    pa.is_data(v)
    pa.describe_data(v) if pa.is_data(v) else None
    assert v.count == 0


def test_showing_a_setting_runs_no_user_repr_or_equality():
    calls = []

    class ReprStr(str):
        def __repr__(self):
            calls.append('repr')
            return 'synthetic'

    class Eq:
        def __eq__(self, other):
            calls.append('eq')
            return False
        __hash__ = object.__hash__

    class Model:
        def __init__(self, a=None, b='x'):
            self.a, self.b = a, b

        def fit(self, X):
            return self

    pa.safe([ReprStr('secret')])
    pa.safe(ReprStr('secret'))
    pa.safe({'k': ReprStr('v')})
    fab.blueprint(Model(a=Eq(), b=ReprStr('y')))
    assert calls == []
