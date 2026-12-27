"""The page: one self-contained HTML file, data that cannot break out of its script, options checked, links
explained, and the page script run under Node at every detail level."""


import json
import math
import subprocess
import warnings

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from caramelab import dessertfab as fab

from . import helpers
from .zoo import CASES


def _routes(F, tmp_path):
    path = tmp_path / 'p.html'
    F.to_html(path)
    out = subprocess.run([helpers.NODE, str(helpers.HARNESS), str(path), '3'], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


x = np.arange(6.0)


def _record(run):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fab.experimental.record() as rec:
            run()
    return rec.factory


def _page_data(page: str) -> dict:
    tag = '<script id="factory-data" type="application/json">'
    i = page.index(tag) + len(tag)
    text = page[i:page.index('</script>', i)]
    def no_constants(c):
        raise ValueError(f'not strict JSON: {c}')
    return json.loads(text, parse_constant=no_constants)


def _run_page(path, frames=600, query=''):
    out = subprocess.run([helpers.NODE, str(helpers.HARNESS), str(path), str(frames), query],
                       capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_a_belt_seen_only_some_of_the_time_is_drawn_as_mixed(tmp_path):
    F = fab.Factory(mode='trace')
    a = F.add_station(name='make', qualname='make', kind='function', role='unknown')
    b = F.add_station(name='use', qualname='use', kind='function', role='unknown')
    F.add_belt(a.id, b.id, label='seen', found_by='trace', evidence='observed')
    for _ in range(3):
        F.add_belt(a.id, b.id, label='guessed', found_by='trace', evidence='inferred')
    out = _routes(F, tmp_path)
    assert out['error'] is None
    assert [r['evidence'] for r in out['routes']] == ['mixed']


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_pages_without_events_still_explain_their_belts(tmp_path):
    # The legend lines for grey, striped and control belts must not depend on recorded events: blueprints and
    # described graphs have none.
    F = fab.Factory(mode='trace')
    a = F.add_station(name='make', qualname='make', kind='function', role='unknown')
    b = F.add_station(name='use', qualname='use', kind='function', role='unknown')
    F.add_belt(a.id, b.id, label='seen', found_by='trace', evidence='observed')
    F.add_belt(a.id, b.id, label='guessed', found_by='trace', evidence='inferred')
    assert 'striped belt' in _routes(F, tmp_path)['legend']
    g = fab.Graph('links')
    x, y = g.step('tuner', role='search'), g.step('model', role='model')
    g.connect(x, y, kind='control')
    assert 'control pipe' in _routes(g.to_factory(), tmp_path)['legend']


@pytest.mark.recording
def test_page_is_self_contained_and_strict(tmp_path):
    F = _record(CASES['grid_search'][0])                  # its settings include error_score=nan
    page = F.to_html(tmp_path / 'f.html', title='Grid <search>')
    assert (tmp_path / 'f.html').read_text(encoding='utf-8') == page
    data = _page_data(page)
    assert data['format'] == F.to_dict()['format'] and data['view'] == {'theme': 'pastel', 'labels': 'both', 'detail': 2}
    assert 'Grid &lt;search&gt;' in page
    assert 'http://' not in page and 'https://' not in page and 'src=' not in page     # nothing fetched
    json.loads(F.to_json(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


@pytest.mark.recording
def test_script_like_text_in_data_cannot_break_out():
    @fab.station(role='postprocess', name='</script><b>x')
    def tidy(p):
        return np.round(p, 2)
    with fab.experimental.record() as rec:
        tidy(np.linspace(0, 1, 5))
    page = rec.factory.to_html()
    assert page.count('</script>') == 2
    assert _page_data(page)['stations'][0]['name'] == '</script><b>x'


def test_options_are_checked():
    F = fab.blueprint(Pipeline([('s', StandardScaler())]))
    for bad in (dict(theme='neon'), dict(labels='all'), dict(detail=4)):
        with pytest.raises(ValueError):
            F.to_html(**bad)
    assert F._repr_html_().startswith('<iframe srcdoc=') and 'sandbox="allow-scripts"' in F._repr_html_()


@pytest.mark.recording
@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
@pytest.mark.parametrize('case', sorted(CASES))
def test_page_renders_and_replays(case, tmp_path):
    F = _record(CASES[case][0])
    for detail in (1, 2, 3):
        path = tmp_path / f'{case}-{detail}.html'
        F.to_html(path, detail=detail)
        n = len(F.events)
        frames = math.ceil(n / max(6, n / 40) / 0.05) + 40             # long enough to replay every event at 1x
        res = _run_page(path, frames)
        assert res['error'] is None, res['error']
        assert res['stats']['fillRect'] > 100 and res['stats']['created'] >= len(F.stations)
        assert res['clock'].startswith(f'{n} / {n} events'), res['clock']


@pytest.mark.skipif(helpers.NODE is None, reason='node is not installed')
def test_blueprint_page_and_selection(tmp_path):
    F = fab.blueprint(Pipeline([('scaler', StandardScaler()), ('clf', LogisticRegression(C=0.5))]))
    F.to_html(tmp_path / 'b.html', theme='night', labels='code', detail=3)
    res = _run_page(tmp_path / 'b.html', 30, '?sel=clf')
    assert res['error'] is None and res['clock'] == 'blueprint (not run)'
    assert 'sklearn.linear_model._logistic.LogisticRegression' in res['panel'] and 'changed' in res['panel']
