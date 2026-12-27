"""The public surface: what dessertfab exports, the roles it knows, and that recording stays experimental and out of
the way of blueprint and compare."""


import subprocess
import sys
import textwrap
import warnings

import pytest

import caramelab.dessertfab as fab

from .zoo import CASES


def _record(run):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fab.experimental.record() as rec:
            out = run()
    return rec, out


@pytest.mark.recording
def test_roles_are_known():
    for case in ('column_transformer', 'hand_stacking'):
        rec, _ = _record(CASES[case][0])
        for s in rec.factory.stations:
            assert s.role in fab.ROLES
            assert 0.0 <= s.confidence <= 1.0


def test_recording_is_not_part_of_the_public_api():
    assert not hasattr(fab, 'record') and 'record' not in fab.__all__


@pytest.mark.recording
def test_recording_lives_in_experimental_and_says_so():
    from caramelab.dessertfab import experimental
    with pytest.warns(experimental.ExperimentalWarning):
        with experimental.record() as rec:
            sum([1, 2])
    assert rec.factory is not None


def test_blueprint_and_compare_never_load_the_recorder():
    code = textwrap.dedent('''
        import sys
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge
        from caramelab import dessertfab as fab
        a = fab.blueprint(Pipeline([('s', StandardScaler()), ('r', Ridge())]))
        b = fab.blueprint(Pipeline([('s', StandardScaler()), ('r', Ridge(alpha=2.0))]))
        fab.compare(a, b).to_html()
        print('caramelab.dessertfab._trace' in sys.modules, sys.getprofile() is None)
    ''')
    with warnings.catch_warnings():
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split() == ['False', 'True']
