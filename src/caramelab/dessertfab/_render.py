"""A factory as one self-contained HTML page: pixel-art machines, belts, rooms and a replay of the recorded events."""
from __future__ import annotations

import html
import json
import os
import tempfile
import webbrowser
from importlib import resources

THEMES = ('pastel', 'night', 'bold')
LABELS = ('dessert', 'both', 'code')


def _asset(name: str) -> str:
    return resources.files('caramelab.dessertfab').joinpath('static', name).read_text(encoding='utf-8')


def to_html(factory, path: str | os.PathLike | None = None, *, title: str | None = None, theme: str = 'pastel',
            labels: str = 'both', detail: int = 2) -> str:
    """The page as a string; also written to ``path`` when given. It needs no network access to open.

    ``factory`` is a Factory, a format 1.0 contract document (dict), or a path or JSON text of either format."""
    if not hasattr(factory, 'to_dict'):
        from ._contract import load
        factory = load(factory)
    if theme not in THEMES:
        raise ValueError(f'theme must be one of {THEMES}')
    if labels not in LABELS:
        raise ValueError(f'labels must be one of {LABELS}')
    if detail not in (1, 2, 3):
        raise ValueError('detail must be 1, 2 or 3')
    data = factory.to_dict()
    data['view'] = dict(theme=theme, labels=labels, detail=detail)
    payload = json.dumps(data, default=str, allow_nan=False).replace('</', '<\\/').replace('<!--', '<\\u0021--')
    page = _asset('page.html')
    mode = factory.meta.get('mode')
    title = html.escape(title or 'dessertfab · ' + {'trace': 'recorded run', 'declared': 'described by hand',
                                                    'import': 'imported'}.get(mode, 'blueprint'))
    for key, value in (('__CSS__', _asset('fab.css')), ('__JS__', _asset('fab.js')), ('__TITLE__', title),
                       ('__DATA__', payload)):
        page = page.replace(key, value)
    if path is not None:
        with open(path, 'w', encoding='utf-8') as f:
            f.write(page)
    return page


def show(factory, **kwargs) -> str:
    """Write the page to a temporary file and open it in the default browser; returns the file path."""
    fd, path = tempfile.mkstemp(prefix='dessertfab-', suffix='.html')
    os.close(fd)
    to_html(factory, path, **kwargs)
    webbrowser.open('file://' + path)
    return path


def frame(page: str, height: int = 720, title: str = 'dessertfab factory') -> str:
    """For notebooks: a page in a sandboxed frame. The whole page is escaped into ``srcdoc``, so nothing of it runs
    in the notebook itself; its script runs only inside the frame."""
    return (f'<iframe srcdoc="{html.escape(page, quote=True)}" style="width:100%;height:{height}px;border:0" '
            f'sandbox="allow-scripts" title="{html.escape(title, quote=True)}"></iframe>')


def repr_html(factory, height: int = 720) -> str:
    """For notebooks: the page in a sandboxed frame."""
    return frame(to_html(factory), height)
