"""Experimental recording, data sources: values built inside a step are not outside data, branch and loop
assignments give only potential sources, and views see writes only where they overlap."""


import numpy as np
import pytest

from caramelab import dessertfab as fab

pytestmark = pytest.mark.recording


class Payload:
    def __init__(self):
        self.shape = (3,)
        self.count = 0

    @property
    def dtype(self):
        self.count += 1
        return 'float64'


class Counter:
    def predict(self, p):
        return np.full(3, p.count)


x = np.arange(6.0)
z = x + 20


def left(v):
    return v + 10


def right(v):
    return v - 10


def consume(v):
    return v.sum()


def _edges(F):
    n = {s.id: s.name for s in F.stations}
    return {(n[b.src], n[b.dst]): b.evidence for b in F.belts}


def _rec(fn):
    with fab.experimental.record(review=True) as rec:
        out = fn()
    assert rec.error is None
    return rec.factory, out


def make(v):
    return v.copy()


def write(v):
    v[:] *= 2


def test_recording_reads_no_property_of_the_users_data():
    m = Counter()
    plain = m.predict(Payload())
    b = Payload()
    with fab.experimental.record(review=True) as rec:
        traced = m.predict(b)
    assert rec.error is None
    np.testing.assert_array_equal(traced, plain)
    assert b.count == 0


def test_a_value_built_on_the_same_line_is_not_outside_data():
    def assigned():
        a = left(x); b = right(z); mixed = np.where(x > 0, a, b); return consume(mixed)  # noqa: E702
    F, _ = _rec(assigned)
    e = _edges(F)
    assert ('mixed', 'consume') not in e
    assert e.get(('left', 'consume')) in ('inferred', 'potential')
    assert e.get(('right', 'consume')) in ('inferred', 'potential')


def test_an_assignment_in_a_branch_that_may_not_run_is_not_chosen_alone():
    def branch_assignment():
        a = left(x)
        b = right(z)
        v = a + 1
        if False:
            v = b + 1
        return consume(v)
    F, out = _rec(branch_assignment)
    assert out == consume(left(x) + 1)
    e = _edges(F)
    assert e.get(('left', 'consume')) in ('inferred', 'potential')       # where v really came from
    assert e.get(('right', 'consume')) in (None, 'potential')            # never claimed as the inferred source


def test_a_write_to_disjoint_strided_view_does_not_reach_the_other_view():
    def strided():
        a = make(x)
        v = a[::2]
        w = a[1::2]
        write(v)
        return consume(w)
    F, _ = _rec(strided)
    assert _edges(F).get(('write', 'consume')) in (None, 'potential')


def test_an_overlapping_strided_view_still_sees_the_write():
    def strided_overlap():
        a = make(x)
        v = a[::2]
        w = a[::4]
        write(v)
        return consume(w)
    F, _ = _rec(strided_overlap)
    assert _edges(F).get(('write', 'consume')) == 'inferred'


def test_a_later_plain_reassignment_replaces_the_earlier_value():
    def reassigned():
        a = left(x)
        b = right(z)
        v = a + 0
        v = b + 0
        return consume(v)
    e = _edges(_rec(reassigned)[0])
    assert e.get(('right', 'consume')) == 'inferred' and e.get(('left', 'consume')) is None


def test_unpacking_loops_and_with_give_only_potential_sources():
    def unpacked():
        a = left(x)
        b = right(z)
        u, _w = a + 0, b + 0
        return consume(u)

    def looped():
        a = left(x)
        b = right(z)
        v = a + 0
        for _ in range(1):
            v = b + 0
        return consume(v)
    for fn in (unpacked, looped):
        e = _edges(_rec(fn)[0])
        assert e.get(('left', 'consume')) == 'potential' and e.get(('right', 'consume')) == 'potential', fn.__name__


def test_a_walrus_in_a_condition_that_always_runs_is_inferred():
    def walrus():
        a = left(x)
        if (v := a + 0) is not None:
            pass
        return consume(v)
    assert _edges(_rec(walrus)[0]).get(('left', 'consume')) == 'inferred'


def test_branches_that_all_build_from_the_same_step_stay_inferred():
    def agreeing():
        a = left(x)
        if a.sum() > 0:
            v = a + 1
        else:
            v = a - 1
        return consume(v)
    e = _edges(_rec(agreeing)[0])
    assert e.get(('left', 'consume')) == 'inferred'
