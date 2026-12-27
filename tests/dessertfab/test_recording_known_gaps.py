"""Experimental recording, known gaps: cases recording still gets wrong, kept as strict expected failures so
a fix is noticed."""


import warnings

import numpy as np
import pytest

from caramelab.dessertfab import adapters as ad
from caramelab.dessertfab import experimental

pytestmark = pytest.mark.recording


BACKLOG = 'known gap of the experimental recorder'


def _record(fn, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with experimental.record(review=True, **kw) as rec:
            fn()
    doc = rec.factory.to_contract()
    name = {c['id']: c['name'] for c in doc['components']}
    return doc, name


def make(z):
    return z.copy()


class Payload:
    def __init__(self):
        self.count = 0

    @property
    def dtype(self):
        self.count += 1
        return 'float64'

    @property
    def shape(self):
        self.count += 1
        return (3,)


class PayloadAdapter(ad.Adapter):
    name = 'payload_backlog'
    capabilities = frozenset({'data'})
    data_types = ((__name__, 'Payload'),)

    def matches(self, o):
        return isinstance(o, Payload)

    def data(self, o):
        return 'payload, shape unknown'


class Consumer:
    def predict(self, p):
        return np.full(3, p.count)


X = np.arange(6.0) + 1


def consume(z):
    return z.sum()


def mutate(z):
    z[:] *= 2


def _inv(doc, name, which):
    return [i for i in doc['invocations'] if name[i['component']] == which]


def wrap(z):
    return make(z)


def expr(z):
    return consume(z + 1)


def fail(z):
    raise RuntimeError('synthetic')


class Model:
    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return X


def identity_model(m):
    return m


@pytest.mark.xfail(strict=True, reason=BACKLOG + ' (a data adapter does not make dtype/shape safe to read)')
def test_a_data_adapter_does_not_unlock_property_reads():
    ad.register(PayloadAdapter())
    try:
        p = Payload()
        _record(lambda: Consumer().predict(p))
    finally:
        ad.unregister('payload_backlog')
    assert p.count == 0


@pytest.mark.xfail(strict=True, reason=BACKLOG + ' (a write through a view makes a new version)')
def test_writing_through_a_view_is_a_new_version():
    def run():
        a = make(X)
        v = a[:]
        mutate(v)
        return consume(a)
    doc, name = _record(run)
    made = {o.get('artifact') for i in _inv(doc, name, 'make') for o in i.get('outputs') or []}
    used = {x.get('artifact') for i in _inv(doc, name, 'consume') for x in i.get('inputs') or []}
    assert made and not (made & used)              # consume did not get the value make returned: it was changed


@pytest.mark.xfail(strict=True, reason=BACKLOG + ' (a wrapper hands over what it returns)')
def test_a_wrapper_is_the_direct_source():
    doc, name = _record(lambda: consume(wrap(X)))
    assert any(i.get('outputs') for i in _inv(doc, name, 'wrap'))
    direct = [e for e in doc['edges'] if name[e['src']] == 'make' and name[e['dst']] == 'consume']
    assert all(e.get('immediate') is not True for e in direct)


@pytest.mark.xfail(strict=True, reason=BACKLOG + ' (parameter ports are kept even when the artifact is unknown)')
def test_a_derived_argument_keeps_its_port():
    doc, name = _record(lambda: expr(make(X)))
    assert all(i.get('inputs') for i in _inv(doc, name, 'consume'))


@pytest.mark.xfail(strict=True, reason=BACKLOG + ' (a call that raised says so on its invocation)')
def test_a_failed_call_has_a_status():
    def run():
        a = make(X)
        try:
            fail(a)
        except RuntimeError:
            pass
        return consume(a)
    doc, name = _record(run)
    assert all(i.get('status') == 'raised' for i in _inv(doc, name, 'fail'))


@pytest.mark.xfail(strict=True, reason=BACKLOG + ' (returning an existing object does not create it)')
def test_returning_an_existing_model_is_not_making_it():
    m = Model()
    doc, name = _record(lambda: identity_model(m).predict(X))
    made = [e for e in doc['edges'] if name[e['src']] == 'identity_model' and e['evidence'] == 'observed'
            and e['source'] == 'return']
    assert made == []
