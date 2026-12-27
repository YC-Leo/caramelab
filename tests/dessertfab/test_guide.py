"""The dessertfab guide's code examples run as written and draw what the guide says they draw."""
import importlib.util
import re
import sys
from pathlib import Path

import pytest

GUIDE = Path(__file__).resolve().parents[2] / 'docs' / 'dessertfab' / 'README.md'


def test_guide_runs(tmp_path, monkeypatch):
    pytest.importorskip('sklearn')
    blocks = re.findall(r'```python\n(.*?)```', GUIDE.read_text(), re.S)
    assert len(blocks) >= 5
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    ns, skipped = {}, set()
    for code in blocks:
        m = re.match(r'# file: (\S+)\n', code)
        need = re.match(r'# requires: (\S+)\n', code)
        if m:
            (tmp_path / m.group(1)).write_text(code)
            importlib.invalidate_caches()        # a module written while running: Python's folder cache may not see it yet
        elif need and importlib.util.find_spec(need.group(1)) is None:
            skipped.add(need.group(1))
        else:
            exec(compile(code, str(GUIDE), 'exec'), ns)
    for mod in ('my_model', 'tiny_net', 'stacking', 'steps', 'boosting'):
        sys.modules.pop(mod, None)

    # what the guide says the page and the comparison show
    bp = ns['bp']
    kinds = {e['kind'] for e in bp.to_contract()['edges']}
    assert {'call', 'state'} <= kinds
    blocks = {b['name'] for b in bp.meta['architecture']['blocks']}
    assert any(n.startswith('shared by') for n in blocks)
    sm = ns['diff'].summary()
    assert sm['constants'] == 1 and sm['implementation'] == 1 and sm['rewired'] >= 1, sm
    assert sm['added'] == sm['removed'] == sm['unknown'] == 0, sm
    assert ns['diff'].status() == {'my_model.MyRegressor#predict': 'implementation', 'my_model.smooth': 'constants'}
    assert ns['diff'].to_dict()['limits']
    pages = ['my_model.html', 'v1.json', 'v2.json', 'diff.html', 'pipeline.html', 'function.html', 'stack.html',
             'training_only.html', 'inference_only.html', 'affogato.html', 'crepe.html', 'v1_again.html', 'churn.html',
             'booster.html']
    pages += [] if 'torch' in skipped else ['tiny_net.html']
    pages += [] if 'mlflow' in skipped else ['stored.html']
    for f in pages:
        assert (tmp_path / f).stat().st_size > 0, f

    # what the examples say they show
    names = {c['name'] for c in ns['stack'].to_contract()['components']}
    assert {'Stack', 'fit', 'predict', 'blender', 'transform'} <= names and any(n.startswith('models[') for n in names)
    assert 'boosting' not in __import__('caramelab.dessertfab', fromlist=['adapters']).adapters.registered()
