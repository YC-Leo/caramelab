"""Reading custom code without running it: blueprints from source.

For every object of the user's own code in a blueprint (and for a bare function given to :func:`blueprint`), the
methods of its class and the helper functions they call are read from the source text with :mod:`ast`; nothing is
imported, called or evaluated. What is found:

* one component per method and per helper function, with its docstring, where it is in the source (the real file,
  relative to the folder it is imported from) and a structural fingerprint of its code (blank lines, comments,
  docstrings, its own name and its position do not count);
* ``call`` links from a method or function to what it calls. ``inferred``: every path through the body that does not
  raise an error makes the call. ``potential``: only some paths do (a branch, a loop, after a conditional ``return``).
  Code after an unconditional ``return`` is never drawn;
* ``data`` links from what made a value to what is given it, within one body. Where branches join, a value is
  ``inferred`` only if every path gives it the same producer; a value passed through a call the reader cannot follow
  is ``potential``;
* ``state`` links from a method that stores an attribute (``self.x = ...``) to a method that reads it: always
  ``potential``, because which runs first, and whether the value is replaced in between, is known only at run time;
* module-level constants the code uses (``FACTOR = 2``), so that a changed constant is a change; module-level objects
  it uses are listed as not compared (``code.external``);
* the stage each method belongs to (from its name, or as declared with :func:`station`; helpers take the stages of the
  methods that call them) and the algorithm block it belongs to in the overview (``meta.architecture``);
* what could not be read: calls through values known only at run time, functions defined inside other functions,
  methods of module-level objects (all listed in ``unresolved`` and counted in the coverage), and code with no source
  (``opaque``). Nothing is guessed for any of them.

An adapter you registered labels a class and the source is still read, unless the adapter says it is
``authoritative``: then the class is drawn only as the adapter describes it.
"""
from __future__ import annotations

import ast
import builtins
import copy
import hashlib
import inspect
import os
import sys
import textwrap
import types

from . import _files, _safe, _torch
from ._params import _stored, is_secret_name, redact

MAX_FUNCTIONS = 400                 # methods and helpers read in one blueprint
MAX_DOC = 2000                      # characters of a user docstring kept (library docstrings: the summary only)
MAX_CONST = 20                      # items of a module-level list, tuple or dict kept as a constant
STAGES = ('training', 'transform', 'inference', 'evaluation')
_STAGE_OF = {'fit': 'training', 'partial_fit': 'training', 'fit_transform': 'training', 'fit_predict': 'training',
             'train': 'training', 'decision_function': 'inference', '__call__': 'inference', 'infer': 'inference',
             'forward': 'inference', 'transform': 'transform', 'inverse_transform': 'transform',
             'score': 'evaluation', 'evaluate': 'evaluation'}


def stage_of_name(name: str) -> str | None:
    if name in _STAGE_OF:
        return _STAGE_OF[name]
    if name.startswith('predict'):
        return 'inference'
    return None


# ---------------------------------------------------------------- what is the user's code, and its text
def _functions_of(cls):
    for v in list(_safe.cdict(cls).values()):
        if _safe.is_one_of(type(v), (staticmethod, classmethod)):
            v = v.__func__
        elif type(v) is property:
            v = v.fget
        if _safe.is_function(v):
            yield v


def _in_session(fn) -> bool:
    """The function was written in an interactive session (a notebook cell) whose source is kept: its file is a
    session entry of the line cache and its module is ``__main__`` or has no file of its own."""
    if _files.session_lines(fn.__code__.co_filename) is None:
        return False
    mod = fn.__module__ if type(fn.__module__) is str else ''
    return mod == '__main__' or _safe.module_file(mod) is None


def _no_source(fn) -> bool:
    """The user's function whose source exists nowhere: written with ``exec`` (or in a session that keeps no text)
    in ``__main__`` or a module with no file. A library's generated functions (their module has a file) are not."""
    f = fn.__code__.co_filename
    if not f.startswith('<') or '<lambda>' in fn.__qualname__ or _files.session_lines(f) is not None:
        return False
    mod = fn.__module__ if type(fn.__module__) is str else ''
    return mod == '__main__' or _safe.module_file(mod) is None


def is_user_class(cls) -> bool:
    """The class is the user's code: its module's file is the user's; or its methods were written in a notebook cell
    (``__main__`` there is the notebook, whatever file it names); or it has no file at all and its methods were
    written with ``exec`` (then its source cannot be read: opaque)."""
    mod = _safe.module(cls)
    if mod == 'builtins' and any(cls is v for v in vars(builtins).values()):
        return False
    f = _safe.module_file(mod)
    if f and mod != '__main__':
        return _files.is_user_file(f)
    fns = list(_functions_of(cls))
    if any(_in_session(fn) for fn in fns):
        return True
    if f:
        return _files.is_user_file(f)
    real = [x for x in (fn.__code__.co_filename for fn in fns) if not x.startswith('<')]
    if real:
        return _files.is_user_file(real[0])
    return bool(fns)


def unwrap(fn):
    """(the function a ``functools.wraps`` decorator wrapped, whether it was decorated)."""
    n, out = 0, fn
    while n < 10:
        inner = (_safe.instance_dict(out) or {}).get('__wrapped__')
        if not _safe.is_function(inner):
            break
        out, n = inner, n + 1
    return out, n > 0


def is_user_function(fn) -> bool:
    if not _safe.is_function(fn) or '<locals>' in fn.__qualname__ or '<lambda>' in fn.__qualname__:
        return False
    real = unwrap(fn)[0]
    if _in_session(real):
        return True
    f = real.__code__.co_filename
    return not f.startswith('<') and _files.is_user_file(f)


def rel_path(filename: str | None) -> str | None:
    """The source file relative to the folder it is imported from (the longest entry of ``sys.path`` holding it), or
    to the working folder; its name alone otherwise. Never the absolute path on this machine."""
    if _files.session_lines(filename) is not None:
        return '<cell>'                                  # a notebook cell: its pseudo-file name changes on every run
    if not filename or filename.startswith('<'):
        return None
    f = os.path.realpath(os.path.abspath(filename))
    best = None
    for p in list(sys.path) + [os.getcwd()]:
        if not isinstance(p, str):
            continue
        root = os.path.realpath(os.path.abspath(p or os.getcwd()))
        if f.startswith(root.rstrip(os.sep) + os.sep) and (best is None or len(root) > len(best)):
            best = root
    rel = os.path.relpath(f, best) if best else os.path.basename(f)
    return rel.replace(os.sep, '/')


def _file_of(obj) -> str | None:
    if _safe.is_function(obj):
        return obj.__code__.co_filename
    fns = list(_functions_of(obj))
    for fn in fns:                                     # where the class's own code is
        if not fn.__code__.co_filename.startswith('<'):
            return fn.__code__.co_filename
    for fn in fns:
        if _files.session_lines(fn.__code__.co_filename) is not None:
            return fn.__code__.co_filename
    return _safe.module_file(_safe.module(obj))


def _session_tree(filename):
    lines = _files.session_lines(filename)
    if lines is None:
        return None
    try:
        return ast.parse(''.join(lines))
    except SyntaxError:
        return None


def _first_line(node) -> int:
    return min([node.lineno] + [d.lineno for d in node.decorator_list])


def _parse_session(obj):
    """(ast node, first line, last line) of a function or class written in a notebook cell, found in the cell's
    cached text by its name and line numbers; None when it cannot be found exactly once."""
    if _safe.is_function(obj):
        tree = _session_tree(obj.__code__.co_filename)
        if tree is None:
            return None
        line, name = obj.__code__.co_firstlineno, obj.__name__
        hits = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name == name and line in (n.lineno, _first_line(n))]
    else:
        fns = [fn for fn in _functions_of(obj) if _files.session_lines(fn.__code__.co_filename) is not None]
        files = {fn.__code__.co_filename for fn in fns}
        if len(files) != 1 or _safe.qualname(obj) != _safe.name(obj):
            return None                                  # one cell, a class at the top of it
        tree = _session_tree(files.pop())
        if tree is None:
            return None
        lines = [fn.__code__.co_firstlineno for fn in fns]
        hits = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == _safe.name(obj)
                and all(_first_line(n) <= x <= n.end_lineno for x in lines)]
    if len(hits) != 1:
        return None
    n = hits[0]
    return n, _first_line(n), n.end_lineno


def _parse(obj):
    """(ast node, first line, last line) of a function or class, or None when its source cannot be read."""
    if (_safe.is_function(obj) and _files.session_lines(obj.__code__.co_filename) is not None) or \
            (_safe.is_class(obj) and
             any(_files.session_lines(fn.__code__.co_filename) is not None for fn in _functions_of(obj))):
        hit = _parse_session(obj)
        if hit is not None:
            return hit
    try:
        lines, start = inspect.getsourcelines(obj)
    except (OSError, TypeError):
        return None
    if not lines:
        return None
    try:
        tree = ast.parse(textwrap.dedent(''.join(lines)))
    except SyntaxError:
        return None
    if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return None
    return tree.body[0], max(start, 1), max(start, 1) + len(lines) - 1


def _strip_docs(node):
    for n in ast.walk(node):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            b = n.body
            if b and isinstance(b[0], ast.Expr) and isinstance(b[0].value, ast.Constant) \
                    and isinstance(b[0].value.value, str):
                n.body = b[1:] or [ast.Pass()]


def fingerprint(node, class_body: bool = False) -> str:
    """sha256 of the code's syntax tree: no docstrings, no line numbers, not its own name. A class keeps its header,
    class-level statements and ``__init__``; its other methods have fingerprints of their own. Structural: the same
    fingerprint means the same code, not a proof of the same behaviour."""
    n = copy.deepcopy(node)
    n.name = ''
    if class_body:
        n.body = [s for s in n.body if not (isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))
                                            and s.name != '__init__')] or [ast.Pass()]
    _strip_docs(n)
    return hashlib.sha256(ast.dump(n, include_attributes=False).encode()).hexdigest()


def doc_of(obj, user: bool) -> dict | None:
    """{summary, text, inherited} from the docstring the code itself carries; None when there is none."""
    inherited = False
    if _safe.is_class(obj):
        raw = _safe.cdict(obj).get('__doc__')
        if not isinstance(raw, str):
            for base in _safe.mro(obj)[1:]:
                if base is object:
                    break
                raw = _safe.cdict(base).get('__doc__')
                if isinstance(raw, str):
                    inherited = True
                    break
    elif _safe.is_function(obj) or _safe.is_builtin(obj):
        raw = obj.__doc__
    else:
        raw = None
    if type(raw) is not str or not raw.strip():
        return None
    text = inspect.cleandoc(raw)
    summary = ' '.join(text.split('\n\n', 1)[0].split())
    out = dict(summary=redact(summary)[:300], inherited=inherited)
    if user:
        out['text'] = redact(text)[:MAX_DOC]
    return out


def _is_sklearn_estimator(t) -> bool:
    return any(_safe.name(k) == 'BaseEstimator' and _safe.module(k).startswith('sklearn.') for k in _safe.mro(t))


def fitted(o):
    """Whether a model has learned, read from what it stores, without calling it. Only where a reliable convention
    applies (scikit-learn estimators, your classes built on them included: attributes ending in '_'): True or False;
    a pipeline whose steps disagree: 'partial'. None everywhere else (networks, other classes)."""
    t = type(o)
    if _torch.is_module(o) or not _is_sklearn_estimator(t):
        return None
    if _safe.name(t) == 'Pipeline' and _safe.module(t).startswith('sklearn.'):
        steps = _stored(o).get('steps')
        if type(steps) is not list or not steps:
            return None
        states = []
        for step in steps:
            if type(step) is not tuple or len(step) != 2:
                return None
            if step[1] is None or type(step[1]) is str:
                continue                                   # 'passthrough' and None steps have nothing to learn
            states.append(fitted(step[1]))
        if not states or any(s is None for s in states):
            return None
        if all(s is True for s in states):
            return True
        if all(s is False for s in states):
            return False
        return 'partial'
    return any(isinstance(k, str) and k.endswith('_') and not k.startswith('__') for k in _stored(o))


_NONE = object()


def stored_attr(o, name):
    """What `o` stores under `name`, read from its own dictionary (and, for a network, the dictionaries where it keeps
    its layers, weights and buffers); _NONE when nothing is stored there. Never runs a property or __getattr__."""
    d = _stored(o)
    if name in d:
        return d[name]
    if _torch.is_module(o):
        for slot in ('_modules', '_parameters', '_buffers'):
            inner = d.get(slot)
            if type(inner) is dict and name in inner:
                return inner[name]
    return _NONE


_INERT = (type(None), bool, int, float, str)        # also the order of set members: numbers before text


def _constant(v, path='', hidden=None, depth=0):
    """A JSON value for a module-level constant (numbers, text, None, short lists, tuples, sets and dicts of them),
    else _NONE. Only exact built-in types are read, so no user code runs (no repr, comparison or iteration of the
    user's classes); sets are kept only when every member is such a value. A value stored under a secret-looking name
    (``API_KEY``, ``password``, ``token``) at any depth is replaced by ``'***'``, credentials inside text (``user:pw@``,
    ``Bearer ...``) are masked, and the path of each is added to `hidden`."""
    hidden = [] if hidden is None else hidden
    t = type(v)
    last = path.rsplit('.', 1)[-1].split('[', 1)[0]
    if last and is_secret_name(last) and not (v is None or v is False or (t is str and not v)):
        if _safe.is_one_of(t, _INERT + (list, tuple, dict, set, frozenset)):
            hidden.append(path)
            return '***'
        return _NONE
    if v is None or _safe.is_one_of(t, (bool, int)):
        return v
    if t is str:
        r = redact(v)
        if r != v:
            hidden.append(path)
        return r
    if t is float:
        return v if v == v and abs(v) != float('inf') else float.__repr__(v)
    if _safe.is_one_of(t, (list, tuple)) and depth < 2 and len(v) <= MAX_CONST:
        out = [_constant(x, f'{path}[{i}]', hidden, depth + 1) for i, x in enumerate(v)]
        return _NONE if any(x is _NONE for x in out) else out
    if _safe.is_one_of(t, (set, frozenset)) and depth < 2 and len(v) <= MAX_CONST:
        if not all(_safe.is_one_of(type(x), _INERT) for x in v):
            return _NONE
        items = sorted(v, key=lambda x: (_safe.index_of(type(x), _INERT), x if type(x) is not type(None) else 0))
        return [_constant(x, f'{path}[{i}]', hidden, depth + 1) for i, x in enumerate(items)]
    if t is dict and depth < 2 and len(v) <= MAX_CONST and all(type(k) is str for k in v):
        out = {k: _constant(x, f'{path}.{k}', hidden, depth + 1) for k, x in v.items()}
        return _NONE if any(x is _NONE for x in out.values()) else out
    return _NONE


# ---------------------------------------------------------------- reading one body
def _reraises(handler) -> bool:
    """Whether an except block always ends by raising (so a path through it never goes on normally)."""
    body = handler.body
    return bool(body) and isinstance(body[-1], ast.Raise) and not any(
        isinstance(n, (ast.Return, ast.Break, ast.Continue)) for b in body for n in ast.walk(b))


def _ends_early(block) -> bool:
    """Whether a block (a ``finally``) contains a return, break or continue, which discards an exception in flight."""
    return any(isinstance(n, (ast.Return, ast.Break, ast.Continue)) for b in block for n in ast.walk(b))


def _dotted(e) -> str | None:
    """``a.b.c`` for a chain of names, else None."""
    parts = []
    while isinstance(e, ast.Attribute):
        parts.append(e.attr)
        e = e.value
    if not isinstance(e, ast.Name):
        return None
    return '.'.join([e.id] + parts[::-1])


# Context managers whose exit never swallows an exception, as (module, name) of the library object. A ``with`` counts
# as one of them only when its expression is proven, through the function's own globals, to be that very object
# (``np.errstate`` where ``np`` is numpy, ``from warnings import catch_warnings``). A name alone proves nothing: any
# other manager may swallow an error, so its body's later statements may be skipped on a path that goes on normally.
_PASSING = (('builtins', 'open'), ('io', 'open'), ('numpy', 'load'), ('numpy', 'errstate'),
            ('warnings', 'catch_warnings'), ('torch', 'no_grad'), ('torch', 'inference_mode'),
            ('torch', 'enable_grad'), ('torch', 'set_grad_enabled'), ('torch', 'autocast'),
            ('torch.amp', 'autocast'), ('concurrent.futures', 'ProcessPoolExecutor'),
            ('concurrent.futures', 'ThreadPoolExecutor'), ('tempfile', 'TemporaryDirectory'),
            ('tempfile', 'NamedTemporaryFile'))


def _copy(env):
    return {k: dict(v) for k, v in env.items()}


def _join(envs):
    """Values where paths meet: a producer is 'inferred' only when every path has it as 'inferred'."""
    envs = [e for e in envs if e is not None]
    if not envs:
        return {}
    if len(envs) == 1:
        return _copy(envs[0])
    out = {}
    for name in set().union(*envs):
        prods = {}
        for e in envs:
            for p, ev in e.get(name, {}).items():
                prods.setdefault(p, []).append(ev)
        out[name] = {p: ('inferred' if len(evs) == len(envs) and all(x == 'inferred' for x in evs) else 'potential')
                     for p, evs in prods.items()}
    return out


def _weaken(prods):
    return {p: 'potential' for p in prods}


def _merge(a, b):
    out = dict(a)
    for p, e in b.items():
        out[p] = 'inferred' if 'inferred' in (out.get(p), e) else e
    return out


def _as_load(t):
    t = copy.copy(t)
    t.ctx = ast.Load()
    return t


class _Body:
    """Calls, data flow and attribute use of one function body.

    `resolve(call node, local names) -> (target id | None, note | None, follows)`: ``follows`` is True when the result
    is known to come from the call's own code or from a library, False when the code is not followed, None when the
    callable is known only at run time."""

    def __init__(self, node, resolve, self_name=None, own_class_arg=None, glb=None):
        self.resolve, self.self_name = resolve, self_name
        self.glb = glb if type(glb) is dict else {}
        self.bound = {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}   # names bound on every path so far
        self.calls: list = []              # (target, 'inferred' | 'potential')
        self.data: list = []               # (producer, consumer, evidence)
        self.notes: list = []              # (line, note, 'unresolved' | 'not_followed')
        self.writes: dict = {}             # attribute -> evidence of the write
        self.reads: set = set()
        self.names: set = set()            # global names the body loads (for constants)
        self.local = {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}
        self.inner = {own_class_arg} if own_class_arg else set()
        self.inner_defs: set = set()       # functions and lambdas defined in this body
        self._sure = None                  # the one call of a guarded block's first statement that always runs
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                self.local.add(n.id)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                self.local.update((a.asname or a.name).split('.')[0] for a in n.names)
            if n is not node and isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.inner_defs.add(n.name)
                self.local.add(n.name)
            if isinstance(n, ast.Assign) and isinstance(n.value, ast.Lambda):
                self.inner_defs.update(t.id for t in n.targets if isinstance(t, ast.Name))
        for n in ast.walk(node):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in self.local:
                self.names.add(n.id)
        self._block(node.body, {}, True)

    # statements: each returns (env after, always after, how it ends, whether some path inside returns)
    def _block(self, body, env, always):
        returns = False
        for s in body:
            env, always, ends, r = self._stmt(s, env, always)
            returns = returns or r
            if ends:
                return env, always, ends, returns
        return env, always, None, returns

    def _branches(self, env, always, blocks, fallthrough=False):
        """Alternative blocks from the same state; what falls through is joined. Code after them runs on every path
        only if no branch returns (a branch that raises does not count)."""
        outs, ret, kinds = [], False, []
        for body in blocks:
            e, _, x, r = self._block(body, _copy(env), False)
            ret = ret or r or x in ('return', 'jump')
            kinds.append(x)
            if x is None:
                outs.append(e)
        if fallthrough:
            outs.append(_copy(env))
        if not outs:
            return env, always, ('raise' if all(k == 'raise' for k in kinds) else 'return'), ret
        return _join(outs), always and not ret, None, ret

    # what can be proven without running the code -------------------------------------------------------------------
    def _is_bound(self, name) -> bool:
        """The name is bound wherever it is used here: a parameter, a local assigned on every path before, or a global
        or built-in that exists and is not assigned in this function."""
        if name in self.bound:
            return True
        return name not in self.local and (name in self.glb or name in vars(builtins))

    def _first_call(self, e):
        """The call that runs first in ``e`` when nothing evaluated before it can raise, else None.

        Looking up the called function counts as part of that call. Every argument before it must be a constant or
        a bound name. An argument that is itself a call runs first only when the outer function is a bound plain
        name (an attribute such as ``self.missing`` is looked up, and may fail, before its arguments run)."""
        if not isinstance(e, ast.Call) or _dotted(e.func) is None:
            return None
        for a in list(e.args) + [k.value for k in e.keywords]:
            if isinstance(a, ast.Constant) or (isinstance(a, ast.Name) and self._is_bound(a.id)):
                continue
            if isinstance(e.func, ast.Name) and self._is_bound(e.func.id):
                return self._first_call(a)
            return None
        return e

    def _first_call_of(self, stmt):
        if isinstance(stmt, (ast.Expr, ast.Return)) or (isinstance(stmt, ast.Assign) and
                                                        all(isinstance(t, ast.Name) for t in stmt.targets)) or \
                (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)):
            return self._first_call(stmt.value)
        return None

    def _passes_exceptions(self, item) -> bool:
        """The manager is proven to be a library one that never swallows an exception (see ``_PASSING``)."""
        e = item.context_expr
        name = _dotted(e.func if isinstance(e, ast.Call) else e)
        if name is None:
            return False
        head, *attrs = name.split('.')
        if head in self.local:
            return False                                  # a parameter or local value: known only at run time
        if head in self.glb:
            v = self.glb[head]
        elif head in vars(builtins):
            v = vars(builtins)[head]
        else:
            return False
        for attr in attrs:
            d = _safe.namespace(v)                        # modules only: no attribute of another object is read
            if attr not in d:
                return False
            v = d[attr]
        for mod, attr in _PASSING:
            known = _safe.namespace(sys.modules.get(mod))  # only libraries already imported; nothing is imported here
            if attr in known and known[attr] is v:
                return True
        return False

    def _guarded(self, body, env, always):
        """A block whose exception may be caught or suppressed: a path can go on normally after any of its
        statements raised. Only the call that runs first in its first statement is attempted on every such path."""
        self._sure = self._first_call_of(body[0]) if always else None
        try:
            e, a, x, r = self._block(body[:1], env, False)
        finally:
            self._sure = None
        if x is None and len(body) > 1:
            e, a, x, r1 = self._block(body[1:], e, False)
            r = r or r1
        return e, a, x, r

    def _stmt(self, s, env, always):
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return env, always, None, False                   # defined here, not run here
        if isinstance(s, ast.Return):
            if s.value is not None:
                self._expr(s.value, env, always)
            return env, always, 'return', True
        if isinstance(s, ast.Raise):
            for x in (s.exc, s.cause):
                if x is not None:
                    self._expr(x, env, always)
            return env, always, 'raise', False
        if isinstance(s, (ast.Break, ast.Continue)):
            return env, always, 'jump', False
        if isinstance(s, ast.If):
            self._expr(s.test, env, always)
            return self._branches(env, always, [s.body, s.orelse])
        if isinstance(s, (ast.For, ast.AsyncFor, ast.While)):
            inner = _copy(env)
            if isinstance(s, ast.While):
                self._expr(s.test, env, always)
                forever = isinstance(s.test, ast.Constant) and bool(s.test.value) and \
                    not any(isinstance(n, ast.Break) for n in ast.walk(s))
            else:
                src = self._expr(s.iter, env, always)
                self._assign(s.target, _weaken(src), inner, False)
                forever = False
            e, _, x, r = self._block(s.body, inner, False)     # zero or more times
            after = _join([env, e])
            e2, _, x2, r2 = self._block(s.orelse, _copy(after), False)
            ret = r or r2 or x == 'return' or x2 == 'return'
            if forever:
                return env, always, 'return', ret
            return _join([after, e2 if x2 is None else None]), always and not ret, None, ret
        if isinstance(s, (ast.With, ast.AsyncWith)):
            for it in s.items:
                src = self._expr(it.context_expr, env, always)
                if it.optional_vars is not None:
                    self._assign(it.optional_vars, src, env, always)
            if all(self._passes_exceptions(it) for it in s.items) or not s.body:
                return self._block(s.body, env, always)
            before = _copy(env)                              # the manager may swallow an exception of the body
            e, _, x, r = self._guarded(s.body, env, always)
            ret = r or x in ('return', 'jump')
            return (_join([before, e]) if x is None else before), always and not ret, None, ret
        if isinstance(s, ast.Try) or type(s).__name__ == 'TryStar':
            before = _copy(env)
            # A handler that does not re-raise lets a path continue after any statement of the body raised: the
            # body's later statements and the else block may then be skipped on a path that goes on normally.
            # A finally block that returns, breaks or continues discards the exception in the same way.
            caught = any(not _reraises(h) for h in s.handlers) or _ends_early(s.finalbody)
            if caught and s.body:
                e, a, x, r = self._guarded(s.body, env, always)
            else:
                e, a, x, r = self._block(s.body, env, always)   # paths that raise are not counted
            if x is None:
                e, a, x, r2 = self._block(s.orelse, e, a and not caught)
                r = r or r2
            outs, ret = ([e] if x is None else []), r or x in ('return', 'jump')
            raises = [x] if x else []
            for h in s.handlers:
                eh, _, xh, rh = self._block(h.body, _join([before, e]), False)
                ret = ret or rh or xh in ('return', 'jump')
                if xh is None:
                    outs.append(eh)
                else:
                    raises.append(xh)
            env2 = _join(outs) if outs else before
            ef, af, xf, rf = self._block(s.finalbody, env2, always)
            if not outs:
                return ef, af, xf or ('raise' if all(k == 'raise' for k in raises) else 'return'), ret or rf
            return ef, always and not (ret or rf), xf, ret or rf
        if type(s).__name__ == 'Match':
            self._expr(s.subject, env, always)
            for c in s.cases:
                if c.guard is not None:                     # evaluated only when its pattern matches
                    self._expr(c.guard, env, False)
            wild = any(type(c.pattern).__name__ == 'MatchAs' and c.pattern.pattern is None and c.guard is None
                       for c in s.cases)
            return self._branches(env, always, [c.body for c in s.cases], fallthrough=not wild)
        if isinstance(s, ast.Assign):
            src = self._expr(s.value, env, always)
            for t in s.targets:
                self._assign(t, src, env, always)
            return env, always, None, False
        if isinstance(s, (ast.AnnAssign, ast.AugAssign)):
            if s.value is not None:
                src = self._expr(s.value, env, always)
                if isinstance(s, ast.AugAssign):
                    src = _merge(self._expr(_as_load(s.target), env, always), src)
                self._assign(s.target, src, env, always)
            return env, always, None, False
        if isinstance(s, (ast.Import, ast.ImportFrom)) and always:
            self.bound.update((a.asname or a.name).split('.')[0] for a in s.names)
        if isinstance(s, ast.Delete):
            self.bound.difference_update(t.id for t in s.targets if isinstance(t, ast.Name))
        for child in ast.iter_child_nodes(s):
            if isinstance(child, ast.expr):
                self._expr(child, env, always)
        return env, always, None, False

    def _attr_of_self(self, e):
        if self.self_name and isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) \
                and e.value.id == self.self_name:
            return e.attr
        return None

    def _assign(self, target, src, env, always=True):
        if isinstance(target, ast.Name):
            env[target.id] = dict(src)
            if always:
                self.bound.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for t in target.elts:
                self._assign(t.value if isinstance(t, ast.Starred) else t, src, env, always)
        elif self._attr_of_self(target) is not None:
            a = self._attr_of_self(target)
            env['self.' + a] = dict(src)
            ev = 'inferred' if always else 'potential'
            self.writes[a] = 'inferred' if 'inferred' in (self.writes.get(a), ev) else ev
        elif isinstance(target, (ast.Attribute, ast.Subscript)):
            self._expr(target.value, env, always)                # obj.x = v, d[k] = v: reads obj / d

    # expressions: returns {producer: evidence} of the value
    def _expr(self, e, env, always) -> dict:
        if e is None:
            return {}
        if isinstance(e, ast.Name):
            return dict(env.get(e.id, {})) if isinstance(e.ctx, ast.Load) else {}
        a = self._attr_of_self(e)
        if a is not None and isinstance(e.ctx, ast.Load):
            self.reads.add(a)
            return dict(env.get('self.' + a, {}))
        if isinstance(e, ast.Call):
            return self._call(e, env, always)
        if isinstance(e, ast.IfExp):
            self._expr(e.test, env, always)
            return _weaken(_merge(self._expr(e.body, env, False), self._expr(e.orelse, env, False)))
        if isinstance(e, ast.Compare) and len(e.comparators) > 1:
            out = _merge(self._expr(e.left, env, always), self._expr(e.comparators[0], env, always))
            for v in e.comparators[1:]:                      # a < b < c: c only when a < b holds
                out = _merge(out, self._expr(v, env, False))
            return _weaken(out)
        if isinstance(e, ast.BoolOp):
            out = self._expr(e.values[0], env, always)
            for v in e.values[1:]:
                out = _merge(out, self._expr(v, env, False))
            return _weaken(out)
        if isinstance(e, ast.Lambda):
            return {}
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            inner, out = _copy(env), {}
            for i, g in enumerate(e.generators):
                src = self._expr(g.iter, inner, always if i == 0 else False)
                self._assign(g.target, _weaken(src), inner, False)
                for f in g.ifs:
                    self._expr(f, inner, False)
                out = _merge(out, _weaken(src))
            parts = [e.key, e.value] if isinstance(e, ast.DictComp) else [e.elt]
            for p in parts:
                out = _merge(out, _weaken(self._expr(p, inner, False)))
            return out
        if isinstance(e, ast.NamedExpr):
            src = self._expr(e.value, env, always)
            self._assign(e.target, src, env, always)
            return src
        out = {}
        for child in ast.iter_child_nodes(e):
            if isinstance(child, ast.expr):
                out = _merge(out, self._expr(child, env, always))
            elif isinstance(child, ast.keyword):
                out = _merge(out, self._expr(child.value, env, always))
        return out

    def _call(self, c, env, always):
        f = c.func
        recv = {}
        if isinstance(f, ast.Attribute) and self._attr_of_self(f) is None:
            recv = self._expr(f.value, env, always)               # the receiver is evaluated first
        elif not isinstance(f, (ast.Name, ast.Attribute)):
            self._expr(f, env, always)
        args = {}
        for a in c.args:
            args = _merge(args, self._expr(a.value if isinstance(a, ast.Starred) else a, env, always))
        for k in c.keywords:
            args = _merge(args, self._expr(k.value, env, always))
        if isinstance(f, ast.Name) and f.id in self.inner:
            return {}                                              # cls(...): builds an object of its own class
        if isinstance(f, ast.Name) and f.id in self.inner_defs:
            self._note(c, f'calls `{f.id}`, a function defined inside this one: read as part of it, not drawn '
                          'separately', 'not_followed')
            return _weaken(_merge(args, recv))
        target, note, follows = self.resolve(c, self.local)
        if note:
            self._note(c, note, 'unresolved' if follows is None else 'not_followed')
        if target is None:
            through = _merge(args, recv)
            return through if follows else _weaken(through)       # an unknown callable may ignore or replace them
        ev = 'inferred' if always or c is self._sure else 'potential'
        self.calls.append((target, ev))
        for p, e in args.items():
            if p != target:
                self.data.append((p, target, 'inferred' if e == 'inferred' and always else 'potential'))
        return {target: 'inferred'}

    def _note(self, c, note, kind):
        if all(n != note for _, n, _ in self.notes):
            self.notes.append((c.lineno, note, kind))


# ---------------------------------------------------------------- the whole reading
class Reader:
    """Adds methods, helpers, calls, data, state and blocks read from source to a Factory a Walker built."""

    def __init__(self, F, walker, labels=None, docs=True):
        self.F, self.W, self.docs = F, walker, docs
        self.labels = labels if type(labels) is dict else {}
        self.by_obj = walker.by_obj                          # id(obj) -> Station
        self.obj_of = {walker.by_obj[id(o)].id: o for o in walker._keep}
        self.method_station: dict = {}                       # (owner station id, name) -> Station
        self.fn_station: dict = {}                           # id(function) -> Station
        self.fn_of: dict = {}                                # station id -> function (as found, before unwrapping)
        self.owner_of: dict = {}                             # method station id -> owner station id
        self.root_id = None
        self.queue: list = []
        self.edges: dict = {}                                # (src, dst, kind, label) -> {'inferred': n, ...}
        self.state: dict = {}                                # method station id -> (writes, reads, owner object)
        self.cov = dict(read=0, unresolved_calls=0, not_followed=0, opaque=0, limited=0)
        self.lib_calls: dict = {}

    # stations ---------------------------------------------------------------
    def _code(self, obj, parsed, class_body=False, defined_in=None, decorated=False):
        node, start, end = parsed
        out = dict(path=rel_path(_file_of(obj)), start=start, end=end, fingerprint=fingerprint(node, class_body))
        if defined_in:
            out['defined_in'] = defined_in
        if decorated:
            out['decorated'] = True
        return out

    def _group_of(self, st):
        for g in self.F.groups:
            if g.station == st.id:
                return g
        return self.F.add_group(st)

    def _doc(self, obj, user):
        return doc_of(obj, user) if self.docs else None

    def _add_fn_station(self, fn, name, qualname, kind, parent, key, owner_obj=None, defined_in=None):
        from ._roles import recognize
        real, decorated = unwrap(fn)
        lab = recognize(fn, is_function=True)
        st = self.F.add_station(name=name, qualname=qualname, kind=kind, parent=parent)
        st.role, st.family, st.confidence, st.recognized_by = lab['role'], lab['family'], lab['confidence'], \
            lab['recognized_by']
        st.dessert = lab.get('dessert')
        st.ran = None
        st.extra['key'] = key
        st.extra['doc'] = self._doc(real, True)
        st.minor = name.startswith('_')
        self.fn_of[st.id] = fn
        parsed = _parse(real)
        if parsed is None:
            st.extra['opaque'] = True
            st.extra['code'] = None
            self.cov['opaque'] += 1
        else:
            st.extra['code'] = self._code(real, parsed, defined_in=defined_in, decorated=decorated)
            st.source = f'{st.extra["code"]["path"]}:{parsed[1]}-{parsed[2]}'
            self.queue.append((st, real, parsed[0], parsed[1], owner_obj))
        return st

    def object_station(self, st, o):
        """Docs, code, fitted state, what was read and (for the user's classes) the methods of one object."""
        from . import _adapters
        if st.extra.get('inventory') == 'opaque':
            return []                                        # not readable without running its code
        cls = type(o)
        user = is_user_class(cls)
        st.extra['doc'] = self._doc(cls, user)
        st.extra['fitted'] = fitted(o)
        if not user:
            st.extra.setdefault('inventory', 'library')
            return []
        parsed = _parse(cls)
        if st.recognized_by.startswith('adapter:'):
            a = _adapters.by_name(st.recognized_by.split(':', 1)[1])
            if a is not None and _safe.lookup(type(a), 'authoritative') is True:
                if parsed is not None:                       # drawn as the adapter says; its methods are not read
                    st.extra['code'] = self._code(cls, parsed, class_body=True)
                st.extra['inventory'] = 'adapter'
                return []
        if parsed is None:
            st.extra['opaque'] = True
            st.extra['code'] = None
            st.extra['inventory'] = 'opaque'
            self.cov['opaque'] += 1
            return []
        st.extra['code'] = self._code(cls, parsed, class_body=True)
        st.source = f'{st.extra["code"]["path"]}:{parsed[1]}-{parsed[2]}'
        made, complete = self._methods(st, o, cls)
        st.extra['inventory'] = 'complete' if complete and st.extra.get('inventory') != 'limited' else 'limited'
        return made

    def _methods(self, st, o, cls):
        seen, out = set(), []
        for klass in _safe.mro(cls):
            if klass is object or not is_user_class(klass):
                continue
            for name, v in list(_safe.cdict(klass).items()):
                if name in seen:
                    continue
                seen.add(name)
                fn = v.__func__ if _safe.is_one_of(type(v), (staticmethod, classmethod)) else v
                if not _safe.is_function(fn) or name == '__init__' or \
                        (name.startswith('__') and name.endswith('__') and name != '__call__'):
                    continue
                out.append((name, fn, klass))
        g, made, complete = None, [], True
        for name, fn, klass in sorted(out, key=lambda x: x[0]):
            if len(self.method_station) + len(self.fn_station) >= MAX_FUNCTIONS:
                complete = False
                self.cov['limited'] += 1
                break
            g = g or self._group_of(st)
            m = self._add_fn_station(fn, name, f'{st.qualname}.{name}', 'method', g.id, f'{st.extra["key"]}#{name}',
                                     owner_obj=o, defined_in=f'{_safe.module(klass)}.{_safe.qualname(klass)}')
            g.members.append(m.id)
            self.method_station[(st.id, name)] = m
            self.owner_of[m.id] = st.id
            made.append(m)
        return made, complete

    def function_station(self, fn):
        hit = self.fn_station.get(id(fn))
        if hit is not None:
            return hit
        if len(self.method_station) + len(self.fn_station) >= MAX_FUNCTIONS:
            self.cov['limited'] += 1
            return None
        key = f'{fn.__module__}.{fn.__qualname__}'
        st = self._add_fn_station(fn, fn.__name__, key, 'function', None, key)
        self.fn_station[id(fn)] = st
        return st

    # resolving a call -------------------------------------------------------
    def _resolver(self, fn, owner_obj, self_name, cur):
        glb = getattr(fn, '__globals__', {}) or {}

        def chain(e):
            """['self', 'a', 'b'] for self.a.b; None when not a plain chain of names."""
            parts = []
            while isinstance(e, ast.Attribute):
                parts.append(e.attr)
                e = e.value
            if isinstance(e, ast.Name):
                return [e.id] + parts[::-1]
            return None

        def library(v, dotted):
            if _safe.is_class(v):
                mod, qn = _safe.module(v), _safe.qualname(v)
            else:
                mod, qn = getattr(v, '__module__', None), getattr(v, '__qualname__', dotted)
            name = f'{mod or ""}.{qn}'.lstrip('.')
            names = self.lib_calls.setdefault(cur[0], [])
            if name not in names and len(names) < 20:
                names.append(name)                           # what the code uses from libraries, for the reader

        def from_value(v, dotted):
            if _safe.is_function(v):
                if is_user_function(v):
                    s = self.function_station(v)
                    return (s.id if s is not None else None), None, True
                if '<locals>' in v.__qualname__ and _files.is_user_file(v.__code__.co_filename):
                    return None, (f'calls `{dotted}`, a function made inside another function (a decorator without '
                                  'functools.wraps?): not followed'), False
                if _no_source(v):
                    return None, (f'calls `{dotted}`, written where its source is not kept (with exec, or in a '
                                  'session that keeps no source): not followed'), False
                library(v, dotted)
                return None, None, True
            if _safe.is_builtin(v) or (_safe.is_class(v) and not is_user_class(v)):
                library(v, dotted)
            return None, None, True                          # a library call, or builds an object of your class

        def resolve(c, local):
            f = c.func
            text = ast.unparse(f)[:80]
            if isinstance(f, (ast.Call, ast.Subscript)):
                return None, f'calls the result of `{text}`, known only when the code runs', None
            ch = chain(f)
            if ch is None:
                return None, None, True
            head = ch[0]
            if self_name is not None and head == self_name and owner_obj is not None:
                return self._resolve_self(owner_obj, ch[1:], text)
            if head in local:
                if len(ch) == 1:
                    return None, f'calls `{text}`, a value known only when the code runs', None
                return None, None, True                      # a method of a local value: an operation on data
            if head not in glb:
                return None, None, True                      # a built-in, or a name this code does not define
            v = glb[head]
            for i, attr in enumerate(ch[1:]):
                if issubclass(type(v), types.ModuleType):
                    d = _safe.namespace(v)
                    if attr not in d:
                        return None, None, True
                    v = d[attr]
                elif _safe.is_class(v):
                    v = _safe.lookup(v, attr)
                    if _safe.is_one_of(type(v), (staticmethod, classmethod)):
                        v = v.__func__
                elif not is_user_class(type(v)) and _stateless(v):
                    library(v, text)                         # a stateless library callable (a numpy ufunc...)
                    return None, None, True
                else:                                        # a method of a module-level object: not followed
                    owner = '.'.join(ch[:i + 1])
                    return None, (f'calls `{text}`, a method of the module-level object `{owner}`: its code is not '
                                  'followed'), False
            return from_value(v, text)

        return resolve

    def _resolve_self(self, o, attrs, text):
        if not attrs:
            return None, None, True
        st = self.by_obj.get(id(o))
        if len(attrs) == 1:                                  # self.m(...)
            m = self.method_station.get((st.id, attrs[0])) if st is not None else None
            if m is not None:
                return m.id, None, True
            v = stored_attr(o, attrs[0])
            v = None if v is _NONE else v
            if v is not None and id(v) in self.by_obj:
                return self.by_obj[id(v)].id, None, True     # self.model(...): calls a part
            if v is not None and is_user_function(v):
                s = self.function_station(v)
                return (s.id if s is not None else None), None, True
            if v is not None and callable(v) and not (_safe.is_function(v) or _safe.is_builtin(v)):
                return None, f'calls `{text}`, a callable stored on the object', None
            return None, None, True                          # an inherited library method or library function
        v = o                                                # self.a.b.m(...): follow what the object stores
        for a in attrs[:-1]:
            v = stored_attr(v, a)
            if v is _NONE:
                return None, None, True
        part = self.by_obj.get(id(v))
        if part is None:
            fn = _safe.lookup(type(v), attrs[-1]) if not _safe.hooked(type(v)) else None
            if _safe.is_function(fn) and is_user_function(fn):   # your own code on an object that is not a part
                return None, (f'calls `{text}`, a method of a stored object that is not drawn as a part: its code '
                              'is not followed'), False
            return None, None, True                          # a method of stored data (self.coef_.dot)
        m = self.method_station.get((part.id, attrs[-1]))
        return (m.id if m is not None else part.id), None, True

    # running the reading ----------------------------------------------------
    def run(self, root_function=None):
        if root_function is not None:
            st = self.function_station(root_function)
            if st is not None:
                self.root_id = st.id
                st.extra['inventory'] = 'opaque' if st.extra.get('opaque') else 'complete'
        objects = [(st, self.obj_of[st.id]) for st in list(self.F.stations) if st.id in self.obj_of]
        for st, o in objects:
            self.object_station(st, o)
        while self.queue:
            st, fn, node, start, owner_obj = self.queue.pop(0)
            self.cov['read'] += 1
            self_name = None
            if owner_obj is not None and node.args.args and type(
                    _safe.lookup(type(owner_obj), fn.__name__)) is not staticmethod:
                self_name = node.args.args[0].arg
            cur = [st.id]
            body = _Body(node, self._resolver(fn, owner_obj, self_name, cur), self_name, self._class_arg(fn, node),
                         glb=getattr(fn, '__globals__', None))
            for target, ev in body.calls:
                self._edge(st.id, target, 'call', ev)
            for p, q, ev in body.data:
                self._edge(p, q, 'data', ev)
            for _, _, kind in body.notes:
                self.cov['unresolved_calls' if kind == 'unresolved' else 'not_followed'] += 1
            st.unresolved = [f'line {start + ln - 1}: {note}' for ln, note, _ in body.notes][:20]
            self._globals_used(st, fn, body.names)
            if self_name is not None:
                self.state[st.id] = (body.writes, body.reads, owner_obj)
        for sid, names in self.lib_calls.items():
            s = self.F.station_by_id(sid)
            if names:
                s.extra['library_calls'] = sorted(names)
        self._state_links()
        self._declarations()
        self._stages()
        self._belts()
        self._architecture()
        for s in self.F.stations:
            s.extra.pop('declared_stage', None)
            s.extra.pop('declared_block', None)
        self.F.meta.setdefault('coverage', {}).update(self.cov)

    def _globals_used(self, st, fn, names):
        glb = getattr(fn, '__globals__', {}) or {}
        consts, external, hidden = {}, [], []
        for n in sorted(names):
            if n not in glb or n.startswith('__'):
                continue
            v = glb[n]
            if _safe.is_function(v) or _safe.is_builtin(v) or _safe.is_class(v) or \
                    issubclass(type(v), types.ModuleType):
                continue
            c = _constant(v, n, hidden)
            if c is not _NONE:
                consts[n] = c
            else:
                external.append(n)
        code = st.extra.get('code')
        if code is not None:
            if consts:
                code['constants'] = consts
            if external:
                code['external'] = external
            if hidden:
                code['redacted'] = sorted(set(hidden))

    def _state_links(self):
        """``state`` links: a method that stores ``self.x`` to a method of the same object that reads it."""
        parts = {id(o) for o in self.W._keep}
        by_owner: dict = {}
        for sid, (writes, reads, o) in self.state.items():
            owner = self.owner_of.get(sid)
            if owner is None:
                continue

            def plain(a, o=o, owner=owner):   # stored data: not a part of the model, not a method
                return not _is_part(o, a, parts) and (owner, a) not in self.method_station

            w = {a: ev for a, ev in writes.items() if plain(a)}
            r = {a for a in reads if plain(a) and (_safe.lookup(type(o), a) is None or a in w)}
            by_owner.setdefault(owner, []).append((sid, w, r))
        for rows in by_owner.values():
            written = set().union(*(set(w) for _, w, _ in rows))
            for sid, w, r in rows:
                self.F.station_by_id(sid).extra['state'] = dict(writes=sorted(w), reads=sorted(r))
            for ws, w, _ in rows:
                for rs, _, r in rows:
                    if ws != rs:
                        for a in sorted(set(w) & r & written):
                            self._edge(ws, rs, 'state', 'potential', label=a)

    def _declarations(self):
        """Ids, stages and blocks you declared with :func:`station` or in ``labels``."""
        from ._roles import declared
        for s in self.F.stations:
            lab = {}
            o = self.obj_of.get(s.id)
            if o is not None:
                if s.extra.get('inventory') != 'opaque':
                    lab.update(declared(o))
            elif s.id in self.fn_of:
                lab.update(declared(self.fn_of[s.id], True))
            key = s.extra.get('key') or ''
            for k in (s.name, key.rsplit('.', 1)[-1], s.qualname, key):
                v = self.labels.get(k)
                if type(v) is dict:
                    lab.update({x: v[x] for x in ('id', 'stage', 'block') if x in v})
            for x in ('id', 'stage', 'block'):
                if type(lab.get(x)) is str and lab[x].strip():
                    s.extra['identity' if x == 'id' else 'declared_' + x] = lab[x]

    @staticmethod
    def _class_arg(fn, node):
        """The first parameter of a classmethod (its own class: `cls(...)` builds one), else None."""
        owner = fn.__qualname__.rsplit('.', 1)[0] if '.' in fn.__qualname__ else None
        cls = (getattr(fn, '__globals__', {}) or {}).get(owner.split('.')[0]) if owner else None
        for part in (owner.split('.')[1:] if owner else ()):
            cls = _safe.cdict(cls).get(part) if _safe.is_class(cls) else None
        if _safe.is_class(cls) and type(_safe.cdict(cls).get(fn.__name__)) is classmethod and node.args.args:
            return node.args.args[0].arg
        return None

    def _edge(self, src, dst, kind, ev, label=''):
        if src is None or dst is None or (kind == 'data' and src == dst):
            return
        c = self.edges.setdefault((src, dst, kind, label), {})
        c[ev] = c.get(ev, 0) + 1

    def _belts(self):
        from ._graph import Belt
        for (src, dst, kind, label), counts in sorted(self.edges.items(),
                                                     key=lambda kv: (kv[0][2], kv[0][0], kv[0][1], kv[0][3])):
            ev = 'inferred' if counts.get('inferred') else 'potential'
            self.F.belts.append(Belt(src=src, dst=dst, label=label, count=sum(counts.values()), found_by='source',
                                     evidence=ev, evidence_counts=dict(sorted(counts.items())), kind=kind))

    def _stages(self):
        S = {s.id: s for s in self.F.stations}
        own, fixed = {}, set()
        for s in self.F.stations:
            if s.kind in ('method', 'function'):
                g = s.extra.get('declared_stage') or (stage_of_name(s.name) if s.kind == 'method' else None)
                own[s.id] = {g} if g else set()
                if g:
                    fixed.add(s.id)
        callers = {}
        for (src, dst, kind, _) in self.edges:
            if kind == 'call' and dst in own:
                callers.setdefault(dst, set()).add(src)
        changed = True
        while changed:
            changed = False
            for sid, cs in callers.items():
                if sid in fixed:
                    continue
                new = set().union(*(own.get(c, set()) for c in cs))
                if not new <= own[sid]:
                    own[sid] |= new
                    changed = True
        for sid, v in own.items():
            S[sid].extra['stages'] = sorted(v)

    def _architecture(self):
        """Blocks for the overview: each entry point (a public method, or the function given to blueprint) with the
        helpers only it uses; helpers used by several entry points in a shared block; what no entry point reaches in a
        block of its own. Blocks you declared win. Each block lists its entry points, stages and members."""
        code = [s for s in self.F.stations if s.kind in ('method', 'function')]
        if not code:
            return
        S = {s.id: s for s in self.F.stations}
        calls = {}
        for (src, dst, kind, _) in self.edges:
            if kind == 'call':
                calls.setdefault(src, set()).add(dst)
        entries = [s for s in code if (s.kind == 'method' and not s.name.startswith('_')) or s.id == self.root_id]
        entry_ids = {e.id for e in entries}
        owners = {self.owner_of.get(e.id) for e in entries}
        label = {}
        for e in entries:
            owner = S.get(self.owner_of.get(e.id))
            label[e.id] = e.name if len(owners) <= 1 or owner is None else f'{owner.name}.{e.name}'
        reach = {s.id: set() for s in code}
        for e in entries:
            seen, todo = set(), list(calls.get(e.id, ()))
            while todo:
                x = todo.pop()
                if x in seen or x in entry_ids:
                    continue
                seen.add(x)
                if x in reach:
                    reach[x].add(e.id)
                todo += list(calls.get(x, ()))
        blocks: dict = {}

        def put(name, by, member, entry_names):
            b = blocks.setdefault(name, dict(name=name, by=by, entries=set(), members=[]))
            if by == 'shared':
                b['stage_key'] = name[1]
            b['entries'] |= set(entry_names)
            b['members'].append(member.id)

        for s in code:
            if s.extra.get('declared_block'):
                own = [label[s.id]] if s.id in entry_ids else []
                put(s.extra['declared_block'], 'declared', s, own + [label[x] for x in reach[s.id]])
            elif s.id in entry_ids:
                put(label[s.id], 'entry', s, [label[s.id]])
            elif len(reach[s.id]) == 1:
                e = next(iter(reach[s.id]))
                put(label[e], 'entry', s, [label[e]])
            elif reach[s.id]:                    # shared helpers: one block per stage and owner
                names = sorted(label[x] for x in reach[s.id])
                stages = tuple(s.extra.get('stages') or ())
                owner = {self.owner_of.get(x) for x in reach[s.id]}
                put(('shared', stages, tuple(sorted(o or '' for o in owner))), 'shared', s, names)
            else:
                put('not called from a public method', 'unreached', s, [])
        order = {x: i for i, x in enumerate(STAGES)}
        out = []
        for b in blocks.values():
            if b['by'] == 'shared':
                names = sorted(b['entries'])
                b['name'] = 'shared by ' + (', '.join(names) if len(names) <= 3 else f'{len(names)} entry points')
                if b['stage_key']:
                    b['name'] += f' ({" + ".join(b["stage_key"])})' if len(names) > 3 else ''
            st = set()
            for m in b['members']:
                st |= set(S[m].extra.get('stages') or ())
            b['stages'] = sorted(st, key=lambda x: (order.get(x, len(order)), x))
            b['entries'] = sorted(b['entries'])
            b['members'] = sorted(b['members'], key=lambda m: (m not in entry_ids, S[m].name))
            first = S[b['members'][0]]
            if b['by'] in ('entry', 'declared') and first.extra.get('doc'):
                b['doc'] = first.extra['doc'].get('summary')
            own = {self.owner_of.get(m) for m in b['members']} - {None}
            b['owner'] = next(iter(own)) if len(own) == 1 else None
            out.append(b)
        rank = {'entry': 0, 'declared': 0, 'shared': 1, 'unreached': 2}
        out.sort(key=lambda b: (min([order.get(x, len(order)) for x in b['stages']] or [len(order) + 1]),
                                rank[b['by']], b['name']))
        for i, b in enumerate(out):
            b['id'] = f'b{i}'
            for m in b['members']:
                S[m].extra['block'] = b['id']
        stages = sorted({x for b in out for x in b['stages']}, key=lambda x: (order.get(x, len(order)), x))
        self.F.meta['architecture'] = dict(stages=stages, blocks=[{k: b[k] for k in (
            'id', 'name', 'by', 'stages', 'entries', 'members', 'owner', 'doc') if k in b} for b in out])


def _is_part(o, attr, parts) -> bool:
    v = stored_attr(o, attr)
    return v is not _NONE and id(v) in parts


def _stateless(v) -> bool:
    """A library object that stores nothing of its own (a numpy ufunc): calling it is a library call."""
    d = _safe.instance_dict(v)
    return d is not None and not any(type(k) is str and not k.startswith('__') for k in d)
