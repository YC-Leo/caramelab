"""Where code lives: the user's own files, or installed libraries and the standard library."""
from __future__ import annotations

import importlib.metadata
import inspect
import json
import linecache
import os
import urllib.parse
import sys
import sysconfig

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_DIRS = tuple(sorted({f(p) + os.sep for k, p in sysconfig.get_paths().items()
                          if k in ('stdlib', 'platstdlib', 'purelib', 'platlib') and p
                          for f in (os.path.abspath, os.path.realpath)}))   # symlinked installs (Homebrew) too
_real: dict[str, str] = {}


_installed: frozenset | None = None        # top-level import names of installed distributions (editable ones too)
_owned: dict | None = None                 # top-level name -> folders where distributions declaring it are installed
_modules: dict[str, str] = {}               # file path -> module name
user_packages: frozenset = frozenset()     # installed packages whose code counts as the user's (record(user_packages=))


def _installed_names() -> frozenset:
    global _installed
    if _installed is None:
        try:
            _installed = frozenset(importlib.metadata.packages_distributions())
        except Exception:                    # pragma: no cover - broken metadata: treat nothing as installed
            _installed = frozenset()
    return _installed


def _roots_of(dist_name: str) -> list:
    """Folders a distribution's files live in: its editable source folder, or the folder it is installed into."""
    try:
        dist = importlib.metadata.distribution(dist_name)
    except Exception:
        return []
    roots = []
    try:
        info = json.loads(dist.read_text('direct_url.json') or '{}')
    except Exception:
        info = {}
    url = info.get('url', '') if isinstance(info, dict) else ''
    if isinstance(info, dict) and (info.get('dir_info') or {}).get('editable') and url.startswith('file://'):
        roots.append(os.path.realpath(urllib.parse.unquote(urllib.parse.urlparse(url).path)))
    try:
        roots.append(os.path.realpath(str(dist.locate_file(''))))
    except Exception:
        pass
    return roots


def _owned_by_distribution(p: str, top: str) -> bool:
    """True when file `p`, whose top-level module is `top`, belongs to an installed distribution that declares `top`:
    the file lies where that distribution is installed (or in its editable source folder) and inside the top-level
    package that import actually found. A local module that only shares a distribution's top-level name is not."""
    global _owned
    if _owned is None:
        _owned = {}
    if top not in _owned:
        try:
            dists = importlib.metadata.packages_distributions().get(top, [])
        except Exception:
            dists = []
        _owned[top] = sorted({r for d in dict.fromkeys(dists) for r in _roots_of(d)})
    roots = _owned[top]
    if not roots:
        return False
    mod = sys.modules.get(top)
    f = getattr(mod, '__file__', None) if mod is not None else None
    if not f:
        return False
    base = os.path.realpath(os.path.dirname(f) if os.path.basename(f) == '__init__.py' else f)
    real = os.path.realpath(p)
    inside_pkg = real == base or real.startswith(base + os.sep)
    return inside_pkg and any(real == r or real.startswith(r + os.sep) for r in roots)


def _module_of(p: str) -> str:
    hit = _modules.get(p)
    if hit is None:
        for name, mod in list(sys.modules.items()):
            f = getattr(mod, '__file__', None)
            if f:
                _modules.setdefault(os.path.abspath(f), name)
        hit = _modules.get(p, '')
    return hit


def session_lines(filename) -> list | None:
    """The source lines of code run in an interactive session (a notebook cell, IPython), as the session keeps them
    in the line cache: an entry with no file time, because the text is not a file on disk. None for anything else,
    such as code run with ``exec`` that left no source. The cache is read directly, so no loader runs."""
    if type(filename) is not str or filename.startswith('<frozen'):
        return None
    e = linecache.cache.get(filename)
    if type(e) is not tuple or len(e) != 4 or e[1] is not None or type(e[2]) is not list or not e[2]:
        return None
    lines = e[2]
    return lines if all(type(x) is str for x in lines) else None


def is_user_file(path: str) -> bool:
    """True for a file of the user's own code: not the standard library, not an installed package (editable installs
    included, unless named in ``user_packages``) and not dessertfab itself."""
    if not path or path.startswith('<'):
        return False
    p = os.path.abspath(path)
    if p.startswith(_HERE):
        return False
    top = _module_of(p).split('.')[0]
    if top and top in user_packages:
        return True
    if p.startswith(_LIB_DIRS):
        return False
    real = _real.get(p)
    if real is None:
        real = _real[p] = os.path.realpath(p)
    if real.startswith(_LIB_DIRS):
        return False
    if not top or top == '__main__' or top not in _installed_names():
        return True
    return not _owned_by_distribution(p, top)


def is_library_type(t: type) -> bool:
    """True when a class is defined in an installed package, the standard library or compiled code."""
    try:
        path = inspect.getsourcefile(t) or inspect.getfile(t)
    except (TypeError, OSError):
        return True                         # built-in or compiled: not the user's code
    return not is_user_file(path)


def is_library_object(o) -> bool:
    """True when the object's class is defined in an installed package or the standard library."""
    return is_library_type(type(o))
