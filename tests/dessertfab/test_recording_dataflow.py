"""Experimental recording, data flow: state rewritten before it is read, merges, changes through views and in
place, and the sources of each argument."""


import numpy as np
import pandas as pd
import pytest

from caramelab import dessertfab as fab
from caramelab.dessertfab._graph import Factory

pytestmark = pytest.mark.recording


x = np.arange(6.0) + 1


class SideEffectParams:
    def __init__(self):
        self.bias = 0

    def get_params(self, deep=False):
        self.bias += 1
        return {'bias': self.bias}

    def predict(self, v):
        return v + self.bias


z = x + 20


def left(v):
    return v + 10


def right(v):
    return v - 10


def _belts(F, dst):
    """{source name: belt} of the belts into the first station called `dst`."""
    names = {s.id: s.name for s in F.stations}
    d = F.station(dst).id
    return {names[b.src]: b for b in F.belts if b.dst == d}


def _rec(fn):
    with fab.experimental.record(review=True) as rec:
        out = fn()
    assert rec.error is None
    return rec.factory, out


class State:
    def fit(self, v):
        self.state = left(v)
        return self

    def reset(self, v):
        self.state = right(v)

    def predict(self, v):
        self.reset(v)
        return self.state * 2


def consume(a, b=None):
    return np.sum(a) if b is None else np.sum(a) + np.sum(b)


def df_left(v):
    return pd.DataFrame({'k': np.arange(len(v)), 'a': v})


def df_right(v):
    return pd.DataFrame({'k': np.arange(len(v)), 'b': v})


def nested_merge():
    a = df_left(x)
    b = df_right(z)
    c = a.merge(b, on='k').assign(c=1)
    return consume(c['b'].to_numpy())


def make(v):
    return v.copy()


def write(v):
    v[:] *= 10


def read(v):
    return v.sum()


def alias_mut():
    a = make(x)
    view = a[:]
    write(view)
    return read(a)


def rename(df):
    df.rename(columns={'a': 'changed'}, inplace=True)


def read_df(df):
    return list(df.columns)


def pandas_mut():
    a = df_left(x)
    rename(a)
    return read_df(a)


def inline():
    a = left(x)
    b = right(z)
    return consume(a + 1, b + 1)


def mixed_direct():
    a = left(x)
    b = right(z)
    return consume(a + b, a)


def assigned():
    a = left(x)
    b = right(z)
    mixed = np.where(x > 0, a, b)
    return consume(mixed)


def test_user_get_params_is_not_called():
    plain = SideEffectParams().predict(x)
    m = SideEffectParams()
    with fab.experimental.record(review=True):
        traced = m.predict(x)
    np.testing.assert_array_equal(plain, traced)
    assert m.bias == 0
    m = SideEffectParams()
    fab.blueprint(m)
    assert m.bias == 0
    np.testing.assert_array_equal(m.predict(x), plain)


def test_state_rewritten_before_the_read_is_not_observed_from_the_old_writer():
    F, _ = _rec(lambda: State().fit(x).predict(z))
    b = _belts(F, 'predict').get('left')
    assert b is None or b.evidence != 'observed'


def test_merge_keeps_both_parents_and_does_not_claim_observed():
    F, _ = _rec(nested_merge)
    into = _belts(F, 'consume')
    assert {'df_left', 'df_right'} <= set(into)
    assert all(into[k].evidence != 'observed' for k in ('df_left', 'df_right'))   # made by library code: a guess


def test_change_through_a_view_is_seen_by_the_next_reader():
    F, _ = _rec(alias_mut)
    into = _belts(F, 'read')
    assert 'write' in into
    assert 'make' not in into or into['make'].evidence != 'observed'


def test_column_rename_in_place_is_a_change():
    F, out = _rec(pandas_mut)
    assert out == ['k', 'changed']
    into = _belts(F, 'read_df')
    assert 'rename' in into
    assert 'df_left' not in into or into['df_left'].evidence != 'observed'


def test_each_argument_gets_its_own_sources():
    F, _ = _rec(inline)
    into = _belts(F, 'consume')
    labels = {k: ' '.join(into[k].labels) for k in ('left', 'right')}
    assert 'for a' in labels['left'] and 'for b' not in labels['left']
    assert 'for b' in labels['right'] and 'for a' not in labels['right']


def test_a_value_used_twice_keeps_both_kinds_of_evidence():
    F, _ = _rec(mixed_direct)
    into = _belts(F, 'consume')
    assert into['left'].evidence_counts.get('observed') and into['left'].evidence_counts.get('inferred')
    assert into['right'].evidence == 'inferred'


def test_value_made_inside_a_step_is_not_outside_data():
    F, _ = _rec(assigned)
    assert not [s for s in F.stations if s.kind == 'input' and s.name == 'mixed']
    into = _belts(F, 'consume')
    assert {'left', 'right'} <= set(into) and all(into[k].evidence == 'inferred' for k in ('left', 'right'))


def test_mixed_evidence_is_kept_per_kind():
    F = Factory('record')
    a = F.add_station(name='a', qualname='a', kind='function')
    b = F.add_station(name='b', qualname='b', kind='function')
    F.add_belt(a.id, b.id, 'guessed input', 'trace', 'inferred')
    F.add_belt(a.id, b.id, 'actual input', 'trace', 'observed')
    belt = F.belts[0]
    assert belt.evidence == 'observed' and belt.count == 2
    assert belt.evidence_counts == {'observed': 1, 'inferred': 1}
    assert {'guessed input', 'actual input'} <= set(belt.labels)
    d = F.to_dict()['belts'][0]
    assert d['evidence_counts'] == {'observed': 1, 'inferred': 1}
