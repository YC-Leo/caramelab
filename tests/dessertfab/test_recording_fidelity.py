"""Experimental recording, fidelity: nothing extra is built, every drawn link was recorded, raised steps,
dropped events and other threads are disclosed, and the layout does not depend on timing."""


import concurrent.futures
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

import caramelab.dessertfab as fab

from . import helpers

pytestmark = pytest.mark.recording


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


def _rec(fn, review=True, **kw):
    with fab.experimental.record(review=review, **kw) as rec:
        out = fn()
    assert rec.factory.meta.get('recording_error') is None
    return rec.factory, out


def _edges(F, evidence=None):
    name = {s.id: s.name for s in F.stations}
    return {(name[b.src], name[b.dst]) for b in F.belts
            if b.found_by != 'return' and (evidence is None or b.evidence == evidence)}


def make_left(x):
    return x + 10


def make_right(x):
    return x - 10


def consume(x):
    return x.sum()


def merge_args(**kwargs):
    return kwargs['left'] + kwargs['right']


def _belt(F, src, dst):
    name = {s.id: s.name for s in F.stations}
    hits = [b for b in F.belts if name[b.src] == src and name[b.dst] == dst and b.found_by != 'return']
    return hits[0] if hits else None


def make_mask(x):
    return x > 0


def left_table(x):
    return pd.DataFrame({'k': [1, 2], 'a': x})


def right_table(x):
    return pd.DataFrame({'k': [1, 2], 'b': x})


def sink(x):
    return x.copy()


class State:
    def fit(self, x):
        self.state = make_left(x)
        return self

    def predict(self, z):
        self.state = z.copy()                                 # overwritten before it is read
        return self.state * 2

    def optional(self, z, enabled):
        return z + self.state if enabled else z * 3           # read only on one branch

    def use(self, z):
        return z + self.state                                 # always read


def read(x):
    return x.sum()


def make(x):
    return x.copy()


def mutate(x):
    x[:] *= 10


def fail(x):
    raise ValueError('intentional test failure')


def ok(x):
    return x * 2


def _fail_then_ok():
    try:
        fail(np.ones(2))
    except ValueError:
        pass
    return ok(np.ones(2))


def outer1(x):
    def helper(x):
        return x + 1
    return helper(x)


def outer2(x):
    def helper(x):
        return x - 1
    return helper(x)


GLOBAL_TABLE = np.ones(3)
LOADED = None


def reads_a_global():
    return GLOBAL_TABLE * 2


def reads_loaded():
    return LOADED * 2


def _page(F, tmp_path, query='?detail=2', frames=60):
    path = tmp_path / 'f.html'
    F.to_html(path)
    out = subprocess.run([helpers.NODE, str(helpers.HARNESS), str(path), str(frames), query],
                       capture_output=True, text=True, timeout=120)
    res = json.loads(out.stdout)
    assert res['error'] is None, res['error']
    return res


class Mixer:
    def __init__(self, gain=1):
        self.gain = gain

    def transform(self, x):
        return x * self.gain


def two_mixers(x):
    return Mixer(2).transform(x) + Mixer(7).transform(x)


def shared_rows(x):
    return x[None, :]


class Engine:
    def __init__(self, k):
        self.k = k

    def predict(self, x):
        return shared_rows(x * self.k)


def two_engines(x):
    a, b = Engine(2), Engine(3)
    return a.predict(x), b.predict(x)


def countdown(x, n):
    return x if n == 0 else countdown(x - 1, n - 1)


class Scorer:
    def __init__(self, table):
        self.table = table

    def score(self):
        return self.table.sum()


class Builder:
    def run(self, x):
        t = self._table(x)
        return Scorer(t).score()

    def _table(self, x):
        return np.vstack([x, x])


@pytest.mark.parametrize('review', [False, True])
def test_recording_builds_no_extra_objects(review):
    class Prebuilt(Counted):
        pass

    np.random.seed(123)
    m = Prebuilt()
    plain = (m.predict(np.ones(2)), Prebuilt().predict(np.ones(2)))
    np.random.seed(123)
    m = Prebuilt()
    before = Prebuilt.built
    with fab.experimental.record(review=review):
        seen = (m.predict(np.ones(2)), Prebuilt().predict(np.ones(2)))
    assert Prebuilt.built == before + 1                       # only the one the code builds
    assert all(np.array_equal(a, b) for a, b in zip(plain, seen))


@pytest.mark.parametrize('review', [False, True])
def test_keyword_arguments_are_followed(review):
    x = np.array([-1., 1., 2.])

    def run():
        a, b = make_left(x), make_right(x)
        v = merge_args(left=a, right=b)
        return consume(v)

    F, _ = _rec(run, review)
    assert {('make_left', 'merge_args'), ('make_right', 'merge_args'), ('merge_args', 'consume')} <= _edges(F)
    assert not [s for s in F.stations if s.kind == 'input' and s.name == 'v']


def test_a_native_call_with_several_inputs_is_inferred_from_its_expression():
    x = np.array([-1., 1., 2.])

    def run():
        mask, a, b = make_mask(x), make_left(x), make_right(x)
        return consume(np.where(mask, a, b))

    F, out = _rec(run)
    assert out == np.where(x > 0, x + 10, x - 10).sum()
    for src in ('make_mask', 'make_left', 'make_right'):
        assert _belt(F, src, 'consume').evidence == 'inferred', src
    assert ('x', 'consume') not in _edges(F)                  # not an outside input that happens to share a name
    assert not {('make_mask', 'results'), ('make_left', 'results'), ('make_right', 'results')} & _edges(F)


def test_a_library_call_keeps_all_its_recorded_inputs():
    x, z = np.array([1., 2.]), np.array([4., 5.])

    def run():
        l, r = left_table(x), right_table(z)
        return sink(l.merge(r, on='k'))

    F, v = _rec(run)
    assert v['b'].tolist() == [4., 5.]
    # A value built by library code from recorded data is linked to every recorded input as 'inferred', since which
    # part came from which input is not seen.
    assert {('left_table', 'sink'), ('right_table', 'sink')} <= _edges(F, 'inferred')
    assert ('sink', 'results') in _edges(F)
    assert not {('left_table', 'results'), ('right_table', 'results')} & _edges(F)


def test_state_overwritten_before_reading_is_not_a_belt():
    x, z = np.array([-1., 1.]), np.array([5., 6.])
    F, out = _rec(lambda: State().fit(x).predict(z))
    assert np.array_equal(out, 2 * z)
    assert ('make_left', 'predict') not in _edges(F)


def test_state_read_on_a_branch_is_marked_potential():
    x, z = np.array([-1., 1.]), np.array([5., 6.])
    F, _ = _rec(lambda: State().fit(x).optional(z, False))
    b = _belt(F, 'make_left', 'optional')
    assert b is None or b.evidence == 'potential'
    F, _ = _rec(lambda: State().fit(x).use(z))
    assert _belt(F, 'make_left', 'use').evidence == 'observed'


def test_a_change_in_place_becomes_the_new_source():
    x = np.array([1., 2.])

    def run():
        a = make(x)
        mutate(a)
        return read(a)

    F, v = _rec(run)
    assert v == 30
    assert ('mutate', 'read') in _edges(F) and ('make', 'read') not in _edges(F)
    assert 'changed in place' in _belt(F, 'mutate', 'read').label
    assert F.station('read').role != 'input'


def test_a_step_that_raised_is_not_shown_as_finished():
    F, _ = _rec(_fail_then_ok)
    assert F.station('fail').raised == 1 and F.station('ok').raised == 0


def test_dropped_events_are_counted_in_coverage():
    F, _ = _rec(_fail_then_ok, max_events=1)
    cov = F.meta['coverage']
    assert len(F.events) == 1 and cov['events_kept'] == 1 and cov['events_dropped'] > 0
    assert cov['events_seen'] == cov['events_kept'] + cov['events_dropped']


def test_work_in_other_threads_is_disclosed():
    def run():
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            return pool.submit(ok, np.ones(2)).result()

    F, out = _rec(run)
    assert np.array_equal(out, 2 * np.ones(2))
    assert F.meta['coverage']['other_threads'] >= 1


def test_a_complete_recording_says_so():
    F, _ = _rec(lambda: ok(np.ones(2)))
    cov = F.meta['coverage']
    assert cov['events_dropped'] == 0 and cov['other_threads'] == 0


def test_functions_with_the_same_name_stay_apart():
    F, _ = _rec(lambda: (outer1(np.ones(2)), outer2(np.ones(2))))
    helpers = F.find('helper')
    assert len(helpers) == 2
    room = {g.id: g.station for g in F.groups}
    assert {F.station_by_id(room[h.parent]).name for h in helpers} == {'outer1', 'outer2'}


def test_a_function_reading_recorded_global_data_is_not_a_data_source():
    """Data made by a recorded step and read through a module variable is a belt; an import-time constant is listed
    on the function, so a function that only reads one is still a data source."""
    global LOADED

    def run():
        global LOADED
        LOADED = make(np.ones(3))
        return reads_loaded()

    F, _ = _rec(run)
    assert F.station('reads_loaded').role != 'input'
    assert ('make', 'reads_loaded') in _edges(F)
    F, _ = _rec(reads_a_global)
    assert F.station('reads_a_global').params['reads GLOBAL_TABLE'].startswith('ndarray')
    LOADED = None


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_page_discloses_partial_and_empty_recordings(tmp_path):
    F, _ = _rec(_fail_then_ok, max_events=1)
    assert 'omitted' in _page(F, tmp_path)['sub']
    with fab.experimental.record() as rec:
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            pool.submit(ok, np.ones(2)).result()
    res = _page(rec.factory, tmp_path)
    assert 'blueprint' not in res['clock'] and 'thread' in res['sub']


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_copies_with_different_settings_are_not_folded(tmp_path):
    F, _ = _rec(lambda: two_mixers(np.ones(2)))
    res = _page(F, tmp_path, '?detail=2&sel=Mixer')
    assert 'copies' not in res['panel']
    assert sum(1 for r in res['routes'] if r['feed']) == 0


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_every_drawn_belt_is_a_recorded_belt(tmp_path):
    x = np.array([1., 2.])

    def run():
        l, r = left_table(x), right_table(x)
        return sink(l.merge(r, on='k')), two_mixers(x)

    F, _ = _rec(run)
    for d in ('1', '2', '3'):
        res = _page(F, tmp_path, f'?detail={d}')
        assert all(r['belts'] for r in res['routes']), d      # each drawn route points at recorded belts
        assert not any(r['feed'] for r in res['routes']), d


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_layout_does_not_depend_on_timing(tmp_path):
    x = np.array([1., 2.])
    F, _ = _rec(lambda: (outer1(x), State().fit(x).use(x)))
    shown = []
    for scale in (1.0, 1e-6, 1e6):
        for s in F.stations:
            for c in s.calls.values():
                c['seconds'] = c['seconds'] * scale if s.kind != 'function' else c['seconds'] / scale
        shown.append(_page(F, tmp_path)['shown'])
    assert len(set(shown)) == 1, shown


def test_a_helper_called_from_two_steps_does_not_link_them():
    F, _ = _rec(lambda: two_engines(np.ones(2)))
    rows = F.find('shared_rows')
    assert len(rows) == 2
    room = {g.id: g.station for g in F.groups}
    assert len({room[r.parent] for r in rows}) == 2           # one in each engine's predict
    name = {st.id: st.name for st in F.stations}
    for r in rows:                                             # each helper feeds only its own caller and the results
        assert {name[b.dst] for b in F.belts if b.src == r.id} <= {'predict', 'results'}
        assert {b.dst for b in F.belts if b.src == r.id and name[b.dst] == 'predict'} == {room[r.parent]}


def test_recursion_stays_in_one_station():
    F, out = _rec(lambda: countdown(np.ones(2), 50))
    assert out.tolist() == [-49., -49.] and len(F.find('countdown')) == 1


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_data_from_a_folded_helper_is_still_drawn(tmp_path):
    F, _ = _rec(lambda: Builder().run(np.ones(2)))
    assert ('_table', '__init__') in _edges(F)
    name = {s.id: s.name for s in F.stations}
    res = _page(F, tmp_path, '?detail=2')
    drawn = {(name[F.belts[i].src], name[F.belts[i].dst]) for r in res['routes'] for i in r['belts']}
    assert ('_table', '__init__') in drawn
    assert any(r['dir'] == 'in' and '_table' in r['label'] for r in res['routes'])
