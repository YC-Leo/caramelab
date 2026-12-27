"""Experimental recording, review mode on Affogato and Crepe: what ran, what was only built, and the page at
every detail level."""


import json
import math
import subprocess
import warnings

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest

import caramelab.dessertfab as fab

from . import helpers
from .reference_flows import SCENARIOS

pytestmark = pytest.mark.recording


def _review(name, **kw):
    run = SCENARIOS[name][0]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        plain = run()
        with fab.experimental.record(user_packages='caramelab', review=True, **kw) as rec:
            out = run()
    assert rec.factory.meta.get('recording_error') is None
    assert out.equals(plain)
    return rec.factory


def _called(F, name):
    return [s for s in F.stations if s.ran and (s.name == name or name in s.calls)]


def load():
    return pd.DataFrame({'a': np.arange(10.), 'b': np.arange(10.) * 2})


def summarise(t):
    return float(t['a'].sum())


def stats(x):
    return dict(mean=np.full(3, x.mean()), spread=np.full(3, x.std()))


def report(rows):
    return pd.DataFrame([{k: float(v[0]) for k, v in r.items()} for r in rows])


def inner(x):
    return x * 2


def outer(x):
    return inner(x).sum()


class Store:
    def keep(self, t):
        self._t = t

    def use(self):
        return float(self._t['b'].mean())


def _belts(F):
    nm = {s.id: s.name for s in F.stations}
    return {(nm[b.src], nm[b.dst], b.found_by): b.label for b in F.belts}


def allocate(x):
    def at(lam):                       # reads x from the function around it: a step, not a data source
        return np.minimum(x, lam)
    return at(1.0) + at(2.0)


class Part:
    def work(self, x):
        return x + 1


def assemble(x):
    return [Part().work(x) for _ in range(3)]


def test_crepe_review_shows_the_retrieval_steps():
    F = _review('crepe_default')
    for step in ('candidates', 'analogue_step', 'distances', 'peak_step', 'make_features', 'to_days'):
        assert _called(F, step), step
    assert not _called(F, 'annual_members') and not _called(F, 'weighted_scenario_bounds')
    gate = F.find('gate')[0]
    # `rel` is made inside analogue_step from the candidates' output, so gate gets an inferred belt from candidates
    # and is not folded as a helper.
    assert gate.params.get('use_age') is False                    # runs, every gate off: settings visible
    assert any(b.dst == gate.id and b.evidence == 'inferred' for b in F.belts)
    assert F.station('Crepe').role == 'model'
    assert not [s for s in F.stations if s.role == 'input' and s.name != 'Y']   # nothing made up as an input


def test_affogato_review_marks_what_was_built_but_not_run():
    F = _review('affogato_default')
    assert F.station('Affogato').role == 'model'
    profile = F.find('EWMAProfile')[0]
    assert profile.ran is False                                    # default switch_lead=8: never used
    assert _called(F, '_fit_ridge') and _called(F, 'analogue_shapes') and _called(F, 'ew_residual_mean')
    out = [F.station_by_id(b.src) for b in F.belts if F.station_by_id(b.dst).role == 'output']
    assert [s.name for s in out] == ['_long']                      # the step that builds the hourly table
    room = {g.id: g.station for g in F.groups}
    s, chain = out[0], []
    while s is not None:
        chain.append(s.name)
        s = F.station_by_id(room[s.parent]) if s.parent else None
    assert 'Affogato' in chain


def test_settings_and_optional_steps_follow_the_configuration():
    F = _review('affogato_smooth_profile')
    assert F.find('EWMAProfile')[0].ran                            # switch_lead=3: used from day 3
    # Without safe_to_build a **params default is unknown, not compared.
    assert 'preset' in F.station('Affogato').changed and 'switch_lead' in F.station('Affogato').defaults_unknown
    from caramelab.affogato import Affogato
    F = _review('affogato_smooth_profile', safe_to_build=[Affogato])
    assert {'preset', 'switch_lead'} <= set(F.station('Affogato').changed)


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_review_page_renders_at_every_detail(tmp_path):
    F = _review('crepe_default')
    n = len(F.events)
    for detail in (1, 2, 3):
        path = tmp_path / f'review-{detail}.html'
        F.to_html(path, detail=detail)
        frames = math.ceil(n / max(6, n / 40) / 0.05) + 40
        res = json.loads(subprocess.run([helpers.NODE, str(helpers.HARNESS), str(path), str(frames)], capture_output=True, text=True,
                                        timeout=120).stdout)
        assert res['error'] is None, res['error']
        assert res['clock'].startswith(f'{n} / {n} events'), res['clock']


def test_review_follows_library_copies_records_state_and_returns():
    with fab.experimental.record(review=True) as rec:
        t = load()
        summarise(t[t['a'] > 2].assign(c=1.0))         # a pandas copy made in this script: still load's table
        s = stats(np.arange(5.))
        report([{'m': s['mean']}, {'m': s['spread']}])  # rows built from another step's arrays
        box = Store()
        box.keep(t)
        box.use()                                        # reads self._t, stored by keep
        outer(np.ones(4))
    B = _belts(rec.factory)
    assert B[('t', 'summarise', 'trace')].endswith('made in your script')   # load() is a data source, named t
    assert ('stats', 'report', 'trace') in B and 'records' in B[('stats', 'report', 'trace')]
    assert B[('t', 'use', 'trace')].startswith('self._t')
    assert ('inner', 'outer', 'return') in B


def test_a_step_that_builds_its_result_with_library_calls_is_its_producer():
    def build(t):
        return t[t['a'] > 1].assign(d=2.0)
    with fab.experimental.record(review=True) as rec:
        build(load())
    B = _belts(rec.factory)
    assert ('build', 'results', 'trace') in B and ('load', 'results', 'trace') not in B


def test_a_closure_reading_data_is_a_step_not_a_source():
    with fab.experimental.record(review=True) as rec:
        allocate(np.arange(5.))
    F = rec.factory
    assert [s.name for s in F.stations if s.role == 'input'] == ['x']
    assert any(lab.startswith('closure x') for lab in _belts(F).values())


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_copies_fold_together_below_detail_3(tmp_path):
    with fab.experimental.record(review=True) as rec:
        assemble(np.arange(4.))
    path = tmp_path / 'copies.html'
    rec.factory.to_html(path)
    shown = {}
    for d in (2, 3):
        res = json.loads(subprocess.run([helpers.NODE, str(helpers.HARNESS), str(path), '2', f'?detail={d}'], capture_output=True,
                                        text=True, timeout=60).stdout)
        assert res['error'] is None, res['error']
        shown[d] = int(res['shown'].split()[0])
    assert shown == {2: 4, 3: 9}      # detail 2: assemble, x, one Part ×3, results; detail 3: each Part and its work
