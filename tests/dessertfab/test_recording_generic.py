"""Experimental recording, generic handling: installed packages stay closed unless opened, views of an output
keep their link, and data sources are named by their variables."""


import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

import caramelab.affogato.model
import caramelab.dessertfab as fab
from caramelab.dessertfab import _files

from .caramelab_runs import run_affogato_week, run_backtest_blend

pytestmark = pytest.mark.recording

# A package counts as the user's own code unless it is installed (with its install metadata). These tests need
# caramelab to be installed, as it is after `pip install`; run from a bare source folder it is the user's code.
needs_installed_caramelab = pytest.mark.skipif(
    _files.is_user_file(caramelab.affogato.model.__file__),
    reason='caramelab is not installed here (a bare source folder), so it counts as user code')


def _record(run, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fab.experimental.record(**kw) as rec:
            out = run()
    return rec.factory, out


def _belts(F):
    name = {s.id: s.name for s in F.stations}
    return {(name[b.src], name[b.dst]) for b in F.belts}


@needs_installed_caramelab
def test_installed_models_are_closed_and_linked():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        plain = run_backtest_blend()
    F, out = _record(run_backtest_blend)
    assert out == plain
    assert F.station('Affogato').role == 'model' and F.station('Crepe').role == 'model'
    assert not [s for s in F.stations if '._engine' in s.qualname or s.name.startswith('_')]
    assert {('y', 'split_last_week'), ('split_last_week', 'Affogato'), ('split_last_week', 'Crepe'),
            ('Affogato', 'blend'), ('Crepe', 'blend'), ('blend', 'mae')} <= _belts(F)
    assert F.station('y').role == 'input' and F.station('y').qualname.endswith('make_series')


@needs_installed_caramelab
def test_user_packages_opens_an_installed_package():
    closed, a = _record(run_affogato_week)
    opened, b = _record(run_affogato_week, user_packages='caramelab')
    assert a.equals(b)
    assert len(opened.stations) > len(closed.stations)
    assert any(s.qualname.startswith('caramelab.affogato') and s.kind == 'function' for s in opened.stations)


def test_views_of_an_output_keep_their_link():
    X, y = np.random.default_rng(0).normal(size=(40, 3)), np.arange(40.)

    def shift(values):
        return values + 1

    def scale(values):
        return values * 2

    def run():
        model = LinearRegression().fit(X, y)
        series = pd.Series(model.predict(X), copy=False)          # a view, not a copy
        return shift(series.to_numpy()[:10]), scale(model.predict(X)[5:])

    F, _ = _record(run)
    assert {('LinearRegression', 'shift'), ('LinearRegression', 'scale')} <= _belts(F)
    assert not [s for s in F.stations if s.role == 'input' and s.name not in ('X', 'y')]


def test_data_sources_are_named_by_their_variables():
    def make_xy():
        rng = np.random.default_rng(1)
        return rng.normal(size=(30, 2)), rng.normal(size=30)

    def run():
        X, target = make_xy()
        return LinearRegression().fit(X, target).predict(X)

    F, _ = _record(run)
    for var in ('X', 'target'):
        st = F.station(var)
        assert st.role == 'input' and st.qualname.endswith('make_xy')
    assert F.station('run').role != 'input'                    # runs recorded steps: a script, not a data source
