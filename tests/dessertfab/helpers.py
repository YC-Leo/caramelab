"""Helpers shared by the dessertfab tests."""
import os
import shutil
import subprocess
import sys
import textwrap

from caramelab import dessertfab as fab

NODE = shutil.which('node')                                   # the page tests run the page script under Node
HARNESS = os.path.join(os.path.dirname(__file__), 'page_harness.mjs')


def doc(obj, **kw):
    """The blueprint of `obj` as a contract document, checked by the validator."""
    d = fab.blueprint(obj, **kw).to_contract()
    assert fab.validate(d) == []
    return d


def names(d):
    """Component id -> name."""
    return {c['id']: c['name'] for c in d['components']}


def edges(d, src=None, kind=None):
    """(source name, target name, kind, evidence) of the document's links, optionally from one source or of one kind."""
    n = names(d)
    return {(n[e['src']], n[e['dst']], e['kind'], e['evidence']) for e in d['edges']
            if (src is None or n[e['src']] == src) and (kind is None or e['kind'] == kind)}


def comp(d, name, kind=None):
    """The one component called `name` (and of `kind`, if given)."""
    hits = [c for c in d['components'] if c['name'] == name and (kind is None or c['kind'] == kind)]
    assert len(hits) == 1, (name, [(c['name'], c['kind']) for c in d['components']])
    return hits[0]


def calls(d, src):
    """Callee name -> evidence of the calls made by the component called `src`."""
    n = names(d)
    return {n[e['dst']]: e['evidence'] for e in d['edges'] if e['kind'] == 'call' and n[e['src']] == src}


def snapshot(tmp_path, tag, source, module='algo', delete_source=False):
    """The blueprint of ``<module>.build()`` made in a new process from `source`; returns the saved file's path.
    With `delete_source`, the module's file is deleted before the blueprint is made."""
    folder = tmp_path / tag
    folder.mkdir()
    (folder / f'{module}.py').write_text(textwrap.dedent(source))
    out = tmp_path / f'{tag}.json'
    code = textwrap.dedent(f'''
        import os, sys
        sys.path.insert(0, {str(folder)!r})
        import {module}
        if {delete_source!r}:
            os.remove({module}.__file__)
        from caramelab import dessertfab as fab
        fab.blueprint({module}.build()).to_json({str(out)!r}, contract=True)
    ''')
    env = dict(os.environ, PYTHONHASHSEED=tag[-1] if tag[-1].isdigit() else '7')
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=300, env=env)
    assert r.returncode == 0, r.stderr
    return str(out)
