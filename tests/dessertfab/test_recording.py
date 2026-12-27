"""Experimental recording of a real run: role recognition on a zoo of pipelines, results unchanged by recording,
profiler hand-back and internal errors contained, and the generic handling of installed packages and data sources."""


import sys
import warnings

import numpy as np
import pytest

import caramelab.dessertfab as fab

from .zoo import CASES

pytestmark = pytest.mark.recording


DEVELOPMENT = CASES


def _record(run):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fab.experimental.record() as rec:
            out = run()
    return rec, out


@pytest.mark.parametrize('case', sorted(DEVELOPMENT))
def test_recognition(case):
    run, kind, expected = DEVELOPMENT[case]
    rec, _ = _record(run)
    assert rec.error is None
    got = {}
    for name in expected:
        hits = rec.factory.find(name)
        got[name] = hits[0].role if hits else None
    right = sum(got[n] == r for n, r in expected.items())
    if kind == 'sklearn':
        assert got == expected
    else:                                                # hand-wired: SPEC target, at least 70% of roles right
        assert right >= 0.7 * len(expected), got


@pytest.mark.parametrize('case', ['pipeline', 'grid_search', 'hand_stacking', 'custom_classes'])
def test_recording_changes_no_result(case):
    run = CASES[case][0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        plain = run()
    _, traced = _record(run)
    np.testing.assert_array_equal(np.asarray(plain, dtype=float), np.asarray(traced, dtype=float))


def test_previous_profiler_is_kept_and_restored():
    seen = []

    def outer(frame, event, arg):
        if event == 'call':
            seen.append(frame.f_code.co_name)

    sys.setprofile(outer)
    try:
        _record(CASES['pipeline'][0])
        assert sys.getprofile() is outer
        assert 'fit' in seen                             # chained while recording
    finally:
        sys.setprofile(None)


def test_internal_error_never_breaks_the_run(monkeypatch):
    def broken(self, frame):
        raise RuntimeError('boom')
    monkeypatch.setattr(fab._trace.Recording, '_on_call', broken)
    rec, out = _record(CASES['pipeline'][0])
    assert out is not None
    assert isinstance(rec.error, RuntimeError)
    assert 'boom' in rec.factory.meta['recording_error']


def test_user_label_wins():
    rec, _ = _record(CASES['plain_functions'][0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fab.experimental.record(labels={'add_features': {'role': 'encode'}}) as rec2:
            CASES['plain_functions'][0]()
    st = rec2.factory.station('add_features')
    assert (st.role, st.confidence, st.recognized_by) == ('encode', 1.0, 'user')


def test_station_decorator():
    @fab.station(role='postprocess', name='rounder')
    def tidy(p):
        return np.round(p, 2)

    with fab.experimental.record() as rec:
        tidy(np.linspace(0, 1, 5))
    st = rec.factory.station('rounder')
    assert st.role == 'postprocess' and st.recognized_by == 'user'
