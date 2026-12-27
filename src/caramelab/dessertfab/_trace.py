"""Tracer: the calls that actually happen during a run and the data passed between them (experimental recording).

Records ML methods (fit, transform, predict, …) on any object, functions defined in your own code, and public
functions of known ML libraries called directly from your code. Library internals are not recorded. Data flow is
followed by object identity: a value returned by one recorded call and later passed to another becomes an 'observed'
belt. What is only guessed (data used through code that cannot be watched, or through library calls) is 'inferred';
what may not have happened is 'potential'. A missing belt is preferred to a false 'observed' one.

Copies that a library makes internally (cross-validation clones inside stacking or a search) are shown as one
station with a call count. Objects in your own code are never merged.
"""
from __future__ import annotations

import ast
import dis
import hashlib
import inspect
import linecache
import sys
import threading
import time
import types
import weakref

from ._graph import Event, Factory
from . import _adapters, _safe, _torch
from . import _files
from ._files import is_library_object, is_user_file as _is_user_file
from ._inspect import Walker, _libraries, children, neural_blocks
from ._params import _stored, call_params, describe_data, is_data, read_settings
from ._roles import CONFIDENCE, is_model_like, recognize

try:
    import numpy as _np
except ImportError:                       # pragma: no cover - numpy comes with every supported library
    _np = None

ML_METHODS = frozenset({'fit', 'partial_fit', 'transform', 'fit_transform', 'predict', 'predict_proba', 'predict_log_proba',
                        'decision_function', 'score', 'forward', 'step', 'zero_grad', 'fit_predict', 'inverse_transform'})
ML_LIBRARIES = ('sklearn', 'xgboost', 'lightgbm', 'catboost', 'torch', 'keras', 'tensorflow', 'statsmodels', 'scipy.optimize')
_WRAPPER_NAMES = frozenset({'wrapper', 'wrapped', 'inner', 'decorated', '_wrapper', 'wrapper_function'})
_WRAPPED_ARGS = ('func', 'f', 'fn', 'function', 'method', 'fit_method', 'wrapped')
_TRANSPARENT = ('mlflow.',)
_SEED_PARAMS = frozenset({'random_state', 'seed', 'random_seed', 'rng'})
MAX_BUFFERS = 512                          # output memory blocks remembered for linking views
MAX_RECORDS = 512                          # longest list of dicts followed as data (review mode)
MAX_MEMBERS = 2048                         # arrays inside one bundle credited to the step that made it
CONTAINER_ROLES = frozenset({'pipeline', 'union', 'route', 'combine', 'search', 'calibrate'})
MAX_CHECK_BYTES = 8_000_000                # largest value checked for changes made in place
CHECK_BUDGET = 256_000_000                 # bytes hashed for those checks in one recording; later values are not checked
_LOADS = frozenset({'LOAD_FAST', 'LOAD_FAST_CHECK', 'LOAD_FAST_BORROW', 'LOAD_FAST_LOAD_FAST',
                    'LOAD_FAST_BORROW_LOAD_FAST_BORROW', 'LOAD_NAME', 'LOAD_GLOBAL', 'LOAD_DEREF'})
_ENDS = frozenset(dis.opmap[n] for n in ('RETURN_VALUE', 'RETURN_CONST', 'YIELD_VALUE', 'RETURN_GENERATOR')
                  if n in dis.opmap)

def _is_bundle(v) -> bool:
    """A dict carrying arrays (``M = {'y': ..., 'dates': ...}``) or a list of such dicts (row records, one table per
    resolution), followed like data in review mode."""
    if isinstance(v, dict):
        return 0 < len(v) <= 64 and any(_safe_is_data(x) for x in v.values())
    return isinstance(v, (list, tuple)) and 0 < len(v) <= MAX_RECORDS and \
        any(isinstance(r, dict) and 0 < len(r) <= 64 and any(_safe_is_data(x) for x in r.values()) for r in v[:8])


_READS: dict = {}


def _is_self(ins) -> bool:
    return ins is not None and ins.opname.startswith('LOAD_FAST') and \
        (ins.argval == 'self' or (isinstance(ins.argval, tuple) and ins.argval[-1] == 'self'))


def _reads(code) -> dict:
    """What a function's code reads from outside its arguments, from its bytecode; cached per code object.

    {'self': ((attribute, certainty), ...), 'closure': (...), 'global': (...)}. Certainty is 'observed' when the read
    comes before any branch, loop, return or call: it ran if the call returned normally, and it read the value found
    when the call started. After a call (``self.reset(x); return self.state``) the value may have been replaced first,
    and after a branch the read may not have run: both are 'potential'. An attribute of ``self`` assigned before any
    read and before any branch is left out: the call reads its own new value, not what an earlier step stored.
    """
    hit = _READS.get(code)
    if hit is not None:
        return hit
    first, branched, called, prev = {}, False, False, None
    out = {'self': {}, 'closure': {}, 'global': {}}
    for ins in dis.get_instructions(code):
        op = ins.opname
        if 'JUMP' in op or op in ('FOR_ITER', 'SEND', 'END_ASYNC_FOR'):
            branched = True
        sure = 'potential' if branched or called else 'observed'
        if op == 'LOAD_ATTR' and _is_self(prev):
            k = ins.argval
            if first.get(k) != 'store':
                first.setdefault(k, 'load')
                if out['self'].get(k) != 'observed':
                    out['self'][k] = sure
        elif op == 'STORE_ATTR' and _is_self(prev):
            first.setdefault(ins.argval, 'store' if not branched else 'load')
        elif op == 'LOAD_DEREF':
            out['closure'].setdefault(ins.argval, sure)
        elif op in ('LOAD_GLOBAL', 'LOAD_NAME'):
            out['global'].setdefault(ins.argval, sure)
        if op in ('RETURN_VALUE', 'RETURN_CONST'):
            branched = True                       # what follows runs only through a jump or an exception handler
        elif op.startswith('CALL') and op != 'CALL_INTRINSIC_1':
            called = True                         # the called code may replace what is read next
        prev = ins
    hit = _READS[code] = {k: tuple(v.items()) for k, v in out.items()}
    return hit


_EXPR: dict = {}


def _expression_names(code, lasti) -> tuple:
    """Names the calling code loads inside the call expression at byte offset `lasti` (``f(np.where(m, a, b))`` gives
    f, np, m, a, b). Python 3.10 keeps no column positions: there, every name loaded on the same line before the call."""
    key = (code, lasti)
    hit = _EXPR.get(key)
    if hit is None:
        names = []
        try:
            pos = list(code.co_positions())[lasti // 2]
        except (AttributeError, IndexError):
            pos = (None,) * 4
            start = max((o for o, _ in dis.findlinestarts(code) if o <= lasti), default=0)
            names = [n for ins in dis.get_instructions(code) if start <= ins.offset < lasti and ins.opname in _LOADS
                     for n in (ins.argval if isinstance(ins.argval, tuple) else (ins.argval,))]
        if None not in pos:
            l0, l1, c0, c1 = pos
            for ins in dis.get_instructions(code):
                p = ins.positions
                if ins.offset >= lasti or ins.opname not in _LOADS or p is None or None in (p.lineno, p.col_offset):
                    continue
                if (p.lineno, p.col_offset) >= (l0, c0) and (p.end_lineno, p.end_col_offset) <= (l1, c1):
                    names += list(ins.argval) if isinstance(ins.argval, tuple) else [ins.argval]
        hit = _EXPR[key] = tuple(dict.fromkeys(names))
    return hit


_ARGS: dict = {}


def _names_in(node) -> tuple:
    return tuple(dict.fromkeys(n.id for n in ast.walk(node) if isinstance(n, ast.Name)))


def _call_node(code, lasti, callee):
    """The ast.Call node of the call being made at byte offset `lasti` of `code`, or None."""
    lines = linecache.getlines(code.co_filename)
    if not lines:
        return None
    try:
        pos = list(code.co_positions())[lasti // 2]
    except (AttributeError, IndexError):
        pos = (None,) * 4
    if None not in pos:
        l0, l1, c0, c1 = pos
        try:
            text = ''.join(lines[l0 - 1:l1])
            enc = text.encode()
            first = len(lines[l0 - 1].encode())
            snippet = enc[c0:first + sum(len(x.encode()) for x in lines[l0:l1 - 1]) + c1 if l1 > l0 else c1].decode()
            node = ast.parse(snippet.strip(), mode='eval').body
        except (SyntaxError, ValueError, UnicodeDecodeError, IndexError):
            return None
        return node if isinstance(node, ast.Call) else None
    line = max((ln for o, ln in dis.findlinestarts(code) if o <= lasti and ln), default=None)   # Python 3.10
    tree, start = _function_tree(code)
    if line is None or tree is None:
        return None
    hits = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and
            getattr(n.func, 'id', getattr(n.func, 'attr', None)) == callee.co_name and
            n.lineno + start - 1 <= line <= n.end_lineno + start - 1]
    return hits[0] if len(hits) == 1 else None                  # the one call of that name on this line


_TREES: dict = {}


def _function_tree(code):
    """(ast of the function whose code this is, its first line in the file); (None, 0) when there is no source."""
    hit = _TREES.get(code)
    if hit is None:
        try:
            src, start = inspect.getsourcelines(code)
            text = ''.join(src)
            tree = ast.parse(inspect.cleandoc('\n' + text) if src[0][:1] in ' \t' else text)
        except (OSError, TypeError, SyntaxError, IndexError):
            tree, start = None, 0
        hit = _TREES[code] = (tree, max(start, 1))
    return hit


def _call_arguments(code, lasti, callee):
    """{parameter name of the called function: ('name', variable) when the caller passed a plain variable, or
    ('expr', names loaded in that argument's expression)} for the call at `lasti`; None when the call cannot be read
    from the source (no source, a wrapper, unpacked arguments)."""
    key = (code, lasti, callee)
    if key in _ARGS:
        return _ARGS[key]
    out = None
    node = _call_node(code, lasti, callee)
    if node is not None:
        n = callee.co_argcount + callee.co_kwonlyargcount
        params = list(callee.co_varnames[:callee.co_argcount])
        star = callee.co_varnames[n] if callee.co_flags & 0x04 else None
        if params and params[0] in ('self', 'cls'):
            params = params[1:]
        out = {}
        for i, a in enumerate(node.args):
            if isinstance(a, ast.Starred):
                break
            p = params[i] if i < len(params) else f'{star}[{i - len(params)}]' if star else None
            if p is not None:
                out[p] = ('name', a.id) if isinstance(a, ast.Name) else ('expr', _names_in(a))
        for k in node.keywords:
            if k.arg is not None:
                out[k.arg] = ('name', k.value.id) if isinstance(k.value, ast.Name) else ('expr', _names_in(k.value))
    _ARGS[key] = out
    return out


_ASSIGNED: dict = {}


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp,
           ast.GeneratorExp)
_BLOCKS = ('body', 'orelse', 'finalbody', 'handlers', 'cases')
_SHAPES: dict = {}


def _function_shape(code):
    """(statement paths, enclosing statement of each node, column shift) of the function of `code`, or None.

    A statement's path is the chain of (compound statement, block) it sits in, from the function down: ``if c: x = 1``
    puts ``x = 1`` in ((if, 'body'),). One statement surely runs before another that follows it when its path is a
    prefix of the other's (same block, or a block that holds the other)."""
    if code in _SHAPES:
        return _SHAPES[code]
    tree, start = _function_tree(code)
    out = None
    if tree is not None:
        fn = tree.body[0] if code.co_name != '<module>' and tree.body and \
            isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)) else tree
        paths, stmt_of = {}, {}

        def visit(node, path):
            for field in _BLOCKS:
                for child in getattr(node, field, None) or ():
                    p = path + ((id(node), field),)
                    paths[id(child)] = p
                    for sub in _walk_scope(child):
                        stmt_of[id(sub)] = child if isinstance(child, ast.stmt) else node   # innermost wins
                    if not isinstance(child, _SCOPES):
                        visit(child, p)
        visit(fn, ())
        try:
            lines = inspect.getsourcelines(code)[0]
            shift = min(len(x) - len(x.lstrip()) for x in lines if x.strip()) if lines[0][:1] in ' \t' else 0
        except (OSError, TypeError, ValueError):
            shift = 0
        out = (fn, start, paths, stmt_of, shift)
    _SHAPES[code] = out
    return out


def _walk_scope(node):
    """ast.walk that does not enter nested functions, classes, lambdas or comprehensions."""
    todo = [node]
    while todo:
        n = todo.pop()
        yield n
        todo.extend(c for c in ast.iter_child_nodes(n) if not isinstance(c, _SCOPES))


def _call_position(code, lasti):
    """(line, column) where the call at `lasti` starts; the column is None on Python 3.10."""
    try:
        pos = list(code.co_positions())[lasti // 2]
        if None not in pos[:3]:
            return pos[0], pos[2]
    except (AttributeError, IndexError):
        pass
    return max((ln for o, ln in dis.findlinestarts(code) if o <= lasti and ln), default=0), None


def _bindings(fn, var):
    """(binding node, statement it belongs to, names its value is made from, exact) for every place the function
    binds local `var`. Exact: a plain ``var = ...``, ``var += ...`` or ``(var := ...)``; unpacking, ``for`` and
    ``with ... as`` give the names of the whole right-hand side."""
    def binds(t):
        return any(isinstance(n, ast.Name) and n.id == var and isinstance(n.ctx, ast.Store) for n in ast.walk(t))
    for n in _walk_scope(fn):
        if isinstance(n, ast.Assign) and any(binds(t) for t in n.targets):
            exact = any(isinstance(t, ast.Name) and t.id == var for t in n.targets)
            yield n, n, _names_in(n.value), exact
        elif isinstance(n, ast.AnnAssign) and n.value is not None and binds(n.target):
            yield n, n, _names_in(n.value), isinstance(n.target, ast.Name)
        elif isinstance(n, ast.AugAssign) and binds(n.target):
            yield n, n, _names_in(n.value) + (var,), isinstance(n.target, ast.Name)
        elif isinstance(n, ast.NamedExpr) and n.target.id == var:
            yield n, None, _names_in(n.value), True
        elif isinstance(n, (ast.For, ast.AsyncFor)) and binds(n.target):
            yield n, ('loop', n), _names_in(n.iter), False
        elif isinstance(n, (ast.With, ast.AsyncWith)):
            for item in n.items:
                if item.optional_vars is not None and binds(item.optional_vars):
                    yield item.optional_vars, n, _names_in(item.context_expr), False


def _assigned_from(code, var, lasti):
    """(names, evidence, alternatives) for local `var` at the call at byte offset `lasti`: the names loaded on the right-hand side
    of the assignment that gave `var` its value. 'inferred' when that is one assignment that surely ran before the call
    (the last one before it, in the same block or one holding the call); 'potential', with the names of every
    assignment that may have given the value, when the last one sits in a branch, loop or ``try`` that may not have
    run, or binds `var` by unpacking. `alternatives`: the names of each assignment that may have given the value (one
    tuple per assignment; empty when 'inferred'). None when the source cannot be read or `var` is never assigned."""
    key = (code, var, lasti)
    if key in _ASSIGNED:
        return _ASSIGNED[key]
    out = None
    shape = _function_shape(code)
    if shape is not None:
        fn, start, paths, stmt_of, shift = shape
        line, col = _call_position(code, lasti)

        def where(n, end=True):
            ln = (n.end_lineno if end else n.lineno) + start - 1
            c = (n.end_col_offset if end else n.col_offset) + shift
            return ln, c

        def before(n):
            """True when `n` ends before the call; None on the call's line when columns are unknown (3.10)."""
            ln, c = where(n)
            if ln == line and col is None:
                return None
            return ln < line or (ln == line and c <= col)
        call_stmt = None
        for n in _walk_scope(fn):                         # the innermost statement holding the call
            if isinstance(n, ast.stmt) and id(n) in paths and n is not fn:
                (l0, c0), (l1, c1) = where(n, end=False), where(n)
                inside = (l0, c0 if col is not None else 0) <= (line, col or 0) <= (l1, c1 if col is not None else 1 << 30)
                if inside and (call_stmt is None or len(paths[id(n)]) >= len(paths[id(call_stmt)])):
                    call_stmt = n
        call_path = paths.get(id(call_stmt), ()) + (((id(call_stmt), 'body'),) if call_stmt is not None else ())
        found = []
        for node, stmt, names, exact in _bindings(fn, var):
            loop = isinstance(stmt, tuple)
            stmt = stmt[1] if loop else stmt if stmt is not None else stmt_of.get(id(node))
            ahead = before(node if not loop else stmt.target)
            if stmt is None or id(stmt) not in paths or ahead is False:
                continue
            if stmt is call_stmt and not loop:
                continue                                  # ``v = f(v)``: its own assignment comes after the call
            path = paths[id(stmt)] + (((id(stmt), 'body'),) if loop else ())
            sure = call_path[:len(path)] == path and ahead is True
            found.append((where(node), names, exact, sure))
        found.sort(key=lambda f: f[0])
        if found:
            if found[-1][2] and found[-1][3]:
                out = (found[-1][1], 'inferred', ())
            else:
                groups = []
                for _, ns, exact, sure in reversed(found):
                    groups.append((ns, exact))
                    if sure:
                        break
                out = (tuple(dict.fromkeys(n for ns, _ in groups for n in ns)), 'potential', tuple(groups))
    _ASSIGNED[key] = out
    return out


def _ended_by_exception(frame) -> bool:
    """True when a 'return' event comes from an exception leaving the frame rather than a return or a yield."""
    try:
        return frame.f_code.co_code[frame.f_lasti] not in _ENDS
    except (IndexError, TypeError):
        return False


def _fingerprint(v):
    """(digest, bytes hashed) of a value's contents, to see whether a call changed it in place; None when it cannot
    be checked cheaply (object columns, values over MAX_CHECK_BYTES). Tensors use their in-place version counter."""
    if type(v).__module__.startswith('torch'):
        ver = getattr(v, '_version', None)
        return (('torch', ver), 0) if ver is not None else None
    bufs = _buffers(v)
    if not bufs:
        return None
    h, n = hashlib.blake2b(digest_size=16), 0
    if type(v).__module__.startswith('pandas'):              # names and labels count: a rename is a change
        try:
            h.update(_labels_key(getattr(v, 'columns', None)))
            h.update(_labels_key(v.index))
        except Exception:
            return None
    for b in bufs:
        if b.dtype.hasobject:
            return None
        n += b.nbytes
        if n > MAX_CHECK_BYTES:
            return None
        h.update(f'{b.shape}{b.dtype}'.encode())
        h.update(_np.ascontiguousarray(b).reshape(-1).view(_np.uint8).data)
    return h.digest(), n


MAX_LABELS_CHECKED = 10_000


def _labels_key(idx) -> bytes:
    """Bytes standing for a pandas Index (column names or row labels); empty for None. Numeric and date labels are
    hashed in full; other labels up to the first MAX_LABELS_CHECKED."""
    if idx is None:
        return b''
    head = f'{type(idx).__name__}{len(idx)}{idx.dtype}'.encode()
    vals = getattr(idx, 'asi8', None)
    if vals is None:
        vals = getattr(idx, '_values', None)
    if isinstance(vals, _np.ndarray) and not vals.dtype.hasobject:
        return head + _np.ascontiguousarray(vals).view(_np.uint8).tobytes()
    return head + repr(list(idx[:MAX_LABELS_CHECKED])).encode()


def _span(a):
    """(root allocation, first byte, last byte) of an array's memory."""
    base = a
    while isinstance(base.base, _np.ndarray):
        base = base.base
    lo, hi = _byte_bounds(a)
    return base, lo, hi


try:
    from numpy.lib.array_utils import byte_bounds as _byte_bounds      # NumPy 2
except ImportError:                                                     # pragma: no cover - NumPy 1
    _byte_bounds = getattr(_np, 'byte_bounds', None)


def _shares(written, a):
    """True when the array written through and array `a` share an element, False when they do not, None when that
    is not known (the written view is gone and one of the two is strided, or the exact check would take too long).
    `written`: (weak reference or None, whether it was contiguous); byte ranges are known to overlap."""
    ref, contiguous = written
    w = ref() if ref is not None else None
    if w is None:
        return True if contiguous and (a.flags.c_contiguous or a.flags.f_contiguous) else None
    try:
        return bool(_np.shares_memory(w, a, max_work=100_000))
    except Exception:                                   # numpy.exceptions.TooHardError
        return None


def _alive(ref):
    """The object behind a weak reference, or the object itself when it was kept directly."""
    return ref() if isinstance(ref, weakref.ref) else ref


def _ref(v, keep):
    """A weak reference to `v`, or `v` itself (kept alive in `keep`) when it cannot be weakly referenced."""
    try:
        return weakref.ref(v)
    except TypeError:
        if keep is not None:
            keep.append(v)
        return v


def _members(v):
    """The arrays and tables inside a bundle."""
    rows = [v] if isinstance(v, dict) else [r for r in v if isinstance(r, dict) and len(r) <= 64]
    return [x for r in rows for x in r.values() if _safe_is_data(x)][:MAX_MEMBERS]


def _safe_is_data(obj) -> bool:
    """is_data for an object that may be half-built (inside its __init__): never raises."""
    try:
        return is_data(obj)
    except Exception:
        return False


def _buffers(x):
    """The numpy arrays holding an array's, Series' or DataFrame's values (empty for anything else)."""
    if _np is None:
        return []
    if isinstance(x, _np.ndarray):
        return [x]
    try:
        blocks = x._mgr.blocks if type(x).__module__.startswith('pandas') else ()
        return [b.values for b in blocks if isinstance(b.values, _np.ndarray)]
    except Exception:
        return []


def _function_of(frame, name):
    """The function object running in this frame: a module-level one, or one defined in the calling scope."""
    code = frame.f_code
    fn = frame.f_globals.get(name)
    if getattr(fn, '__code__', None) is code:
        return fn
    caller = frame.f_back
    if caller is not None:
        for x in list(caller.f_locals.values()):
            if getattr(x, '__code__', None) is code:
                return x
    return None


def _wraps_call(lib_frame, code) -> bool:
    """True when `lib_frame` is a wrapper made by a decorator around the function whose code is `code`: the wrapped
    function is one of its own variables (``func`` in ``functools.wraps`` style wrappers)."""
    try:
        return any(getattr(x, '__code__', None) is code for x in lib_frame.f_locals.values())
    except Exception:
        return False


def _caller_name(v, frame):
    """The name the calling code uses for a value, looked up by identity a few frames out."""
    f = frame.f_back
    for _ in range(4):
        if f is None:
            return None
        if not _is_user_file(f.f_code.co_filename):   # a library's own variable names (xgboost's inner_f has 'arg')
            f = f.f_back                               # are not what the calling code calls the value
            continue
        for scope in (f.f_locals, f.f_globals):
            for k, x in scope.items():
                if x is v and not k.startswith('_') and k not in ('args', 'kwargs', 'self'):
                    return k
        f = f.f_back
    return None


class _Call:
    __slots__ = ('station', 'method', 'start', 'parent', 'inputs', 'obj', 'ids', 'models', 'last', 'owner', 'closed',
                 'checks', 'inv')

    def __init__(self, station, method, start, parent, inputs, obj=None):
        self.station, self.method, self.start, self.parent, self.inputs = station, method, start, parent, inputs
        self.obj = obj
        self.ids = set()
        self.models = []
        self.last = None                    # the part of this call that finished most recently
        self.owner = None                   # review: the object station of a method call
        self.closed = False                 # reads data through its closure or a global: not a data source
        self.checks = []                    # (value, fingerprint) of inputs, to see changes made in place
        self.inv = None                     # its invocation record, when within the budget


class Recording:
    """Context manager returned by :func:`record`. After the ``with`` block, ``.factory`` holds the result."""

    def __init__(self, labels=None, max_events=20000, hide_internals=True, user_packages=(), review=False,
                 safe_to_build=(), max_invocations=5000):
        self.max_invocations = max(0, int(max_invocations))
        self.review = review
        self.safe_to_build = tuple(safe_to_build or ())
        self.labels = labels
        self.max_events = max_events
        self.hide_internals = hide_internals
        if isinstance(user_packages, str):
            user_packages = (user_packages,)
        self.user_packages = frozenset(p.split('.')[0] for p in user_packages)
        self.factory: Factory | None = None

    # ---------------------------------------------------------------- recording
    def __enter__(self):
        self._prev_user = _files.user_packages
        _files.user_packages = self.user_packages
        self.F = Factory(mode='trace')
        self._t0 = time.perf_counter()
        self._stack: list[_Call] = []
        self._frames: dict[int, _Call] = {}
        self._keyed: dict = {}                 # station key -> Station
        self._base: dict = {}                  # station id -> definition key (recursion check)
        self._by_id: dict[int, object] = {}    # id(recorded object) -> Station
        self._container: dict[str, bool] = {}  # station id -> holds other models
        self._parts: dict[str, set] = {}       # station id -> classes of its declared parts
        self._sources: dict[str, dict] = {}    # data-source station id -> {id(output): station named by variable}
        self._bufs: list = []                  # (weakref to an output's memory block, producing Station), newest last
        self._objs: dict[str, object] = {}      # station id -> the object it was made from
        self.error: BaseException | None = None  # an internal error that switched recording off
        self._keep = []                        # recorded objects and inputs, kept alive so ids stay unique
        self._producer: dict[int, tuple] = {}  # id(value) -> (weakref or value, Station, label)
        self._inputs: dict[int, object] = {}   # id(value) -> input Station
        self._derive: dict[int, tuple] = {}    # id(library frame) -> (source Station, name of the step calling it)
        self._via: dict[int, tuple] = {}       # id(value) -> (step name, _Call) whose library calls made it from data
        self._roots: list = []                 # objects of top-level calls, for the inspector
        self._consumed: dict = {}              # id(value) -> weakref or value: data some recorded call took in
        self._root_outputs: list = []
        self._also: dict = {}                  # id(value) -> (ref, [further Stations it was made from], [ingredients])
        self._changed_by: dict = {}            # id(value) -> (ref, name of the step that changed it in place)
        self._writes: list = []                # (weakref to root allocation, first byte, last byte, Station, seq,
                                               #  weakref to the view written through)
        self._seq = 0                          # order of productions and changes made in place
        self._made_at: dict = {}               # id(value) -> seq when its producer was recorded
        self._dropped = 0
        self._seen = 0
        self._unchecked = 0                    # inputs that could not be checked for changes made in place
        self._budget = CHECK_BUDGET
        self._ports: dict = {}                 # (station id, direction, name) -> port id
        self._arts: dict = {}                  # id(value) -> (weakref or value, artifact id)
        self._made_model: dict = {}            # id(model) -> (weakref or model, function Station that returned it)
        self._inv_dropped = 0
        self._art_dropped = 0
        self._threads: set = set()             # other threads that ran your code during the recording
        self._adapter_errors = len(_adapters.errors())
        self._prev = sys.getprofile()
        self._prev_threads = threading.getprofile() if hasattr(threading, 'getprofile') else None
        self._thread = threading.get_ident()
        threading.setprofile(self._probe)
        sys.setprofile(self._profile)
        return self

    def _probe(self, frame, event, arg):
        """Profile of threads started during the recording: notes that your code ran there, then switches itself off.
        Those threads are not recorded (one thread is)."""
        try:
            if event == 'call' and _is_user_file(frame.f_code.co_filename):
                self._threads.add(threading.get_ident())
                sys.setprofile(None)
        except Exception:                   # never disturb the thread being watched
            sys.setprofile(None)

    def __exit__(self, *exc):
        sys.setprofile(self._prev)
        threading.setprofile(self._prev_threads)
        try:
            self._finish()
        except Exception as e:              # a partial factory is still returned; the run itself is unaffected
            self.error = self.error or e
        finally:
            _files.user_packages = self._prev_user
        if self.error is not None:
            self.F.meta['recording_error'] = f'{type(self.error).__name__}: {self.error}'
        self.factory = self.F
        return False

    def _profile(self, frame, event, arg):
        if self.error is None and threading.get_ident() == self._thread:
            try:
                if event == 'call':
                    self._on_call(frame)
                elif event == 'return':
                    call = self._frames.pop(id(frame), None)
                    if call is not None:
                        self._on_return(call, arg, _ended_by_exception(frame))
                    elif self._derive:
                        hit = self._derive.pop(id(frame), None)
                        if hit is not None:
                            self._derived(arg, *hit)
            except Exception as e:          # never break the code being recorded: stop recording, keep the error
                self.error = e
        if self._prev is not None:
            self._prev(frame, event, arg)

    def _what(self, frame):
        """(kind, target, name) when this frame should be recorded, else None."""
        code = frame.f_code
        name = code.co_name
        if name.startswith('<'):
            return None
        f_locals = frame.f_locals
        if code.co_argcount > 0 and code.co_varnames[0] == 'self' and 'self' in f_locals:
            obj = f_locals['self']
            if name == 'backward' and type(obj).__module__.startswith('torch'):
                return 'backward', obj, name                # loss.backward(): credited to whatever made the loss
            if type(obj).__module__.startswith(_TRANSPARENT):
                return None                                # serving wrappers (MLflow pyfunc): show what they hold
            if name in ML_METHODS and not is_data(obj):
                return 'object', obj, name
            if self.review and (not name.startswith('__') or name in ('__init__', '__call__')) and \
                    _is_user_file(code.co_filename) and not _safe_is_data(obj):
                return 'object', obj, name                 # review: every method of your own objects
            if name == '__call__' and _is_user_file(code.co_filename):     # a user's callable step object
                return 'object', obj, name
            return None
        if _is_user_file(code.co_filename):
            fn = frame.f_globals.get(name)
            return 'function', _function_of(frame, name), name
        caller = frame.f_back
        if caller is None or not _is_user_file(caller.f_code.co_filename) or name.startswith('_'):
            return None
        mod = frame.f_globals.get('__name__', '')
        if not mod.startswith(ML_LIBRARIES):
            return None
        fn = frame.f_globals.get(name)
        if name in _WRAPPER_NAMES or set(code.co_freevars) & set(_WRAPPED_ARGS):   # a decorator's wrapper (inner_f):
            # name the function it wraps, or skip it
            for k in _WRAPPED_ARGS:
                inner = f_locals.get(k)
                if callable(inner) and hasattr(inner, '__name__'):
                    if inner.__name__ in ML_METHODS or inner.__name__.startswith('_'):
                        return None                      # a wrapped method (fit) is recorded itself; __init__ isn't a step
                    return 'function', inner, inner.__name__
            return None
        return 'function', fn, name

    def _station_for(self, kind, target, name, frame):
        parent = self._stack[-1] if self._stack else None
        if kind == 'object':
            if id(target) in self._by_id:
                return self._by_id[id(target)]
            cls = type(target)
            qual = f'{cls.__module__}.{cls.__qualname__}'
            params, changed, unknown = read_settings(target, self.safe_to_build)
            key = ('obj', id(target))
            if parent is not None and any(c.station.role == 'search' for c in self._stack):
                key = ('clone', parent.station.id, qual)                       # search trials: one station per slot
            elif parent is not None and parent.station.recognized_by.startswith('library'):
                same = sorted((k, v) for k, v in params.items() if k not in _SEED_PARAMS)
                key = ('twin', parent.station.id, qual, repr(same))   # library-made copies; seeds alone don't count
            st = self._keyed.get(key)
            if st is None:
                lab = recognize(target, overrides=self.labels)
                st = self.F.add_station(name=lab.get('name') or cls.__name__, qualname=qual, kind='object',
                                        params=params, changed=changed, defaults_unknown=unknown)
                self._apply(st, lab, parent)
                self._keyed[key] = st
                self._objs[st.id] = target
                if parent is None or parent.station.kind == 'function':
                    self._roots.append(target)
            self._by_id[id(target)] = st
            self._keep.append(target)
            return st
        mod = frame.f_globals.get('__name__', '?')
        fn = target if target is not None else types.SimpleNamespace(__name__=name, __module__=mod)
        # One station per definition (two functions sharing a name stay apart) and per calling step (a helper called
        # from two steps is drawn in each); a recursive call stays in the station already running.
        base = ('fn', getattr(target, '__code__', None) or frame.f_code)
        again = self._running(base)
        if again is not None:
            return again
        key = base + (parent.station.id if parent is not None else None,)
        st = self._keyed.get(key)
        if st is None:
            lab = recognize(fn, is_function=True, overrides=self.labels)
            st = self.F.add_station(name=lab.get('name') or name, qualname=f'{getattr(fn, "__module__", mod)}.{name}',
                                    kind='function')
            self._apply(st, lab, parent)
            self._keyed[key] = st
            self._base[st.id] = base
        return st

    def _running(self, base):
        """The station of a call already on the stack with the same definition (recursion), if any."""
        for c in reversed(self._stack):
            if self._base.get(c.station.id) == base:
                return c.station
        return None

    @staticmethod
    def _apply(st, lab, parent):
        st.role, st.family, st.confidence, st.recognized_by = lab['role'], lab['family'], lab['confidence'], lab['recognized_by']
        st.dessert = lab.get('dessert')
        st.parent = parent.station.id if parent is not None else None

    @staticmethod
    def _data_args(frame, review=False, target=None):
        code = frame.f_code
        wrapped = getattr(target, '__code__', None)
        if wrapped is not None and wrapped is not code and code.co_flags & 0x0C:
            bound = _bind_wrapped(frame, target)          # a library wrapper (inner_f(*args, **kwargs)): use the
            if bound is not None:                         # wrapped function's own parameter names
                found = [(k, v) for k, v in bound.items() if k != 'self' and (is_data(v) or (review and _is_bundle(v)))]
                return found, bound
        n = code.co_argcount + code.co_kwonlyargcount
        names = list(code.co_varnames[:n])
        star = None
        if code.co_flags & 0x04:                                  # *args
            star = code.co_varnames[n]
            names.append(star)
        values = {k: frame.f_locals[k] for k in names if k in frame.f_locals}
        if code.co_flags & 0x08:                                  # **kwargs: each keyword is an input of its own
            kw = frame.f_locals.get(code.co_varnames[n + (star is not None)])
            if isinstance(kw, dict):
                values.update({f'{k}': v for k, v in kw.items() if isinstance(k, str) and k not in values})
        found = []
        for k, v in values.items():
            if k == 'self':
                continue
            if k == star and isinstance(v, tuple):
                found += [(f'{k}[{i}]', x) for i, x in enumerate(v) if is_data(x)]
            elif is_data(v) or (review and _is_bundle(v)):
                found.append((k, v))
        return found, values

    def _on_call(self, frame):
        what = self._what(frame)
        if what is None:
            if self.review:
                self._lib_lineage(frame)
            return
        kind, target, name = what
        if kind == 'object' and self._stack and self._stack[-1].obj is target and self._stack[-1].method == name:
            return                                        # super().fit() inside fit: the same call, not a second one
        if kind == 'backward':
            hit = self._producer.get(id(target))
            if hit is not None:
                st = hit[1]
                c = st.calls.setdefault('backward', dict(count=0, seconds=0.0))
                c['count'] += 1
                self._event(time.perf_counter() - self._t0, 'backward', st.id, 'backward', {})
            return
        if self._stack and self.hide_internals:
            top = self._stack[-1]
            if self._is_lib(top) and not (kind == 'object' and target is top.obj):
                if not self._is_container(top):
                    return                                # inside a library model or transformer: its internals
                if kind == 'object' and not _safe.is_one_of(type(target), self._part_types(top)):
                    return                                # a container's helper, not one of its declared parts
        data, values = self._data_args(frame, self.review, target if kind == 'function' else None)
        if kind == 'function' and not data and not _is_user_file(frame.f_code.co_filename):
            return                                        # a library builder (make_pipeline, ...): no data passes
        st = self._station_for(kind, target, name, frame)
        if kind == 'object' and self._made_model:
            made = self._made_model.pop(id(target), None)        # the model a function returned is used now
            if made is not None and _alive(made[0]) is target and made[1] is not st:
                self.F.add_belt(made[1].id, st.id, label=f'{type(target).__name__} · returned by {made[1].name}',
                                found_by='return', immediate=True, src_port=self._out_port(made[1]))
        owner = None
        if self.review and kind == 'object' and _is_user_file(frame.f_code.co_filename):
            owner, st = st, self._method_station(st, name)     # review: each method is a step inside its object
        t = time.perf_counter() - self._t0
        mode = _torch.mode(target) if name == 'forward' else None    # training or inference pass of a network
        if kind == 'function' and not st.params:
            st.params = call_params(values)
        direct = {id(v) for _, v in data}
        checks = []
        arg_in = []
        check = (kind == 'function' and _is_user_file(frame.f_code.co_filename)) or owner is not None
        flow = dict(mode=mode) if mode else {}
        for argname, v in data:
            if self._handed_down(v) and not self.review:
                self._consume(v)
                continue                                  # a container passing its own input to its steps
            if self._origin(v) is None and self._view_of(v) is None:
                guessed = self._inferred(v, frame, direct, argname, st)
                if guessed:                               # built by code that cannot be watched, from recorded data
                    for x, val, how in guessed:
                        if x.id != st.id and not self._is_ancestor(x):
                            self.F.add_belt(x.id, st.id, label=f'{describe_data(val)} · into the expression for '
                                            f'{argname}', found_by='trace', evidence=how, immediate=False,
                                            src_port=self._out_port(x), dst_port=self._port(st, 'in', argname),
                                            artifact=self._artifact_of(val))
                            self._event(t, 'flow', st.id, name, dict(src=x.id, **flow))
                        self._consume(val)
                    self._consume(v)
                    continue
            src = self._source_of(v, argname, frame)
            hit = self._later_write(v, src)                   # changed since, through another view of its memory
            writer, how = hit if hit is not None else (None, None)
            if writer is not None and writer.id != st.id and not self._is_ancestor(writer):
                self.F.add_belt(writer.id, st.id, label=f'{describe_data(v)} · changed in place by {writer.name} '
                                'through another view' + ('' if how == 'inferred' else ' (may not overlap)'),
                                found_by='trace', evidence=how, immediate=False,
                                dst_port=self._port(st, 'in', argname))
                self._event(t, 'flow', st.id, name, dict(src=writer.id, **flow))
            srcs = [src]
            if self.review and _is_bundle(v):                 # arrays inside a bundle keep the step that made them
                for m in _members(v):
                    if self._produced(m):
                        x = self._producer[id(m)][1]
                        if x not in srcs:
                            srcs.append(x)
            v_art = self._artifact_of(v)
            if v_art is None and src is not None and src.kind == 'input' and self._inputs.get(id(v)) is src:
                v_art = self._artifact(v, src, self._out_port(src))       # data from outside: first seen here
            arg_in.append(dict(port=self._port(st, 'in', argname), artifact=v_art))
            also = self._also_of(v) if self._produced(v) else ()
            derived = self._produced(v) and id(v) in self._via     # built by library calls: which parent fed which
            for x in srcs + [x for x in also if x not in srcs]:     # part is not known
                if x.id != st.id and not self._is_ancestor(x):
                    via = self._via.get(id(v)) if (x is src or x in also) and self._produced(v) else None
                    changed = self._changed_by.get(id(v)) if x is src else None
                    label = describe_data(v) + (f' · made in {via[0]}' if via else '') + \
                        (f' · changed in place by {changed[1]}' if changed and _alive(changed[0]) is v else '')
                    sure = (derived and (x is src or x in also)) or (writer is not None and x is src)
                    handed = x is src and not sure and v_art is not None
                    self.F.add_belt(x.id, st.id, label=label, found_by='trace',
                                    evidence='inferred' if sure else 'observed', immediate=True if handed else
                                    False if (sure or x is not src) else None,
                                    src_port=self._out_port(x), dst_port=self._port(st, 'in', argname),
                                    artifact=v_art if x is src else None)
                    self._event(t, 'flow', st.id, name, dict(src=x.id, **flow))
            self._consume(v)
            if check and not _safe_is_data(target if kind == 'object' else None):
                fp = _fingerprint(v) if self._budget > 0 else None
                if fp is None:
                    self._unchecked += 1
                else:
                    self._budget -= fp[1]
                    checks.append((v, fp[0]))
        if owner is not None:
            self._state_reads(frame, target, st, t, name)
        closed = self._closure_reads(frame, st, t, name) if kind == 'function' else False
        if kind == 'function' and _is_user_file(frame.f_code.co_filename):
            closed = self._global_reads(frame, st, t, name) or closed
        if st.role == 'input' and not st.recognized_by.startswith('library') and \
                (closed or any(self._origin(v) is not None for _, v in data)):
            st.role, st.confidence, st.recognized_by = 'unknown', 0.0, 'unknown'   # uses recorded data: not a source
        call = _Call(st, name, t, self._stack[-1] if self._stack else None, [describe_data(v) for _, v in data],
                     target if kind == 'object' else None)
        call.ids = {id(v) for _, v in data}
        call.owner = owner
        call.closed = closed
        call.checks = checks
        for x in (st, owner):                             # methods listed in the order their calls start
            if x is not None:
                x.calls.setdefault(name, dict(count=0, seconds=0.0))
        if len(self.F.invocations) < self.max_invocations:
            call.inv = dict(id=f'i{len(self.F.invocations)}', component=st.id, method=name, count=1, seconds=0.0,
                            inputs=arg_in, outputs=[])
            self.F.invocations.append(call.inv)
        else:
            self._inv_dropped += 1
        if kind == 'function':                            # models handed to a function (cross_val_score(model, ...))
            vals = [x for v in values.values() for x in (v if isinstance(v, tuple) else (v,))]
            call.models = [v for v in vals if is_model_like(v)]
        self._frames[id(frame)] = call
        self._stack.append(call)
        self._event(t, 'enter', st.id, name, dict(inputs=call.inputs) if call.inputs else {})

    # ---------------------------------------------------------------- the record: ports, artifacts, calls
    def _port(self, st, direction, name):
        """Id of the named input or output of a station (made the first time it is used)."""
        key = (st.id, direction, name)
        pid = self._ports.get(key)
        if pid is None:
            pid = self._ports[key] = f'{st.id}:{direction}:{name}'
            self.F.ports.append(dict(id=pid, component=st.id, name=name, direction=direction))
        return pid

    def _artifact(self, v, st, port):
        """A new artifact (one version of a value): who made it, through which port, and what it looks like (never
        its values). None once the budget is spent."""
        if len(self.F.artifacts) >= 4 * self.max_invocations:
            self._art_dropped += 1
            self._arts.pop(id(v), None)
            return None
        aid = f'a{len(self.F.artifacts)}'
        a = dict(id=aid, component=st.id, port=port, description=describe_data(v))
        shape, dtype = getattr(v, 'shape', None), getattr(v, 'dtype', None)
        try:
            if shape is not None:
                a['shape'] = [int(n) if n is not None else None for n in tuple(shape)]
        except (TypeError, ValueError):
            pass
        if dtype is not None and not callable(dtype):
            a['dtype'] = str(dtype)
        self.F.artifacts.append(a)
        try:
            self._arts[id(v)] = (weakref.ref(v), aid)
        except TypeError:
            self._arts[id(v)] = (v, aid)
        return aid

    def _artifact_of(self, v):
        hit = self._arts.get(id(v))
        return hit[1] if hit is not None and _alive(hit[0]) is v else None

    def _out_port(self, st):
        """The port a station's data leaves by: what a function or method returns; an input's data."""
        return self._port(st, 'out', 'data' if st.kind == 'input' else 'return')

    def _is_lib(self, call):
        """A call into library code: a recognised library, or any object whose class lives in an installed package."""
        return call.station.recognized_by.startswith('library') or \
            (call.obj is not None and not _torch.is_module(call.obj) and is_library_object(call.obj))

    def _public_parts(self, call):
        return children(call.obj, public_only=not call.station.recognized_by.startswith('library'))[0]

    def _part_types(self, call):
        hit = self._parts.get(call.station.id)
        if hit is None:
            parts = self._public_parts(call) if call.obj is not None else [(None, m) for m in call.models]
            hit = self._parts[call.station.id] = tuple(type(c) for _, c in parts)
        return hit

    def _is_container(self, call):
        """A library object that holds other models (a pipeline, a wrapper, a search) shows its parts."""
        st = call.station
        hit = self._container.get(st.id)
        if hit is None:
            hit = st.role in CONTAINER_ROLES or bool(call.models) or \
                (call.obj is not None and bool(self._public_parts(call)))
            self._container[st.id] = hit
        return hit

    def _handed_down(self, v):
        i = id(v)
        return any(i in c.ids for c in self._stack if c.station.kind != 'function')

    def _is_ancestor(self, st):
        """Data handed down from a container to its own steps is not a separate belt."""
        return any(c.station is st for c in self._stack)

    def _source_of(self, v, argname, frame=None):
        hit = self._producer.get(id(v))
        if hit is not None:
            ref, st, _ = hit
            obj = ref() if isinstance(ref, weakref.ref) else ref
            if obj is v:
                return self._named_source(st, v, frame)
        view = self._view_of(v)                      # a column, slice or .to_numpy() of a recorded output
        if view is not None:
            return view
        st = self._inputs.get(id(v))
        if st is None:
            for c in reversed(self._stack):          # made inside a library container or a nested user function
                if c.last is not None and _torch.is_module(c.obj) and not _torch.is_library_module(c.obj):
                    return c.last                     # inside your network's forward: from the layer that just ran
                if self._is_lib(c) and (c.station.kind != 'function' or c.models):
                    return c.station
                if self.review and c.parent is not None:  # review: made inside a step, not a new input
                    return c.station
                if c.station.kind == 'function' and c.parent is not None and \
                        not c.station.recognized_by.startswith('library'):
                    return c.station
            if frame is not None:
                argname = _caller_name(v, frame) or argname
            st = self._new_input(v, argname)
        return st

    def _inferred(self, v, frame, direct, argname=None, st=None):
        """(Station, value, evidence) of recorded data the calling code used to build `v`, when `v` itself was made
        by code that cannot be watched: the expression of that argument (``consume(np.where(mask, a, b))``), or, for a
        local variable passed by name, the right-hand side of the assignment that gave it its value
        (``m = np.where(...); consume(m)``): 'inferred', or 'potential' when that assignment may not have run."""
        caller, hops = frame.f_back, 0
        while caller is not None and not _is_user_file(caller.f_code.co_filename) and hops < 3 and \
                _wraps_call(caller, frame.f_code):
            caller, hops = caller.f_back, hops + 1     # a decorator's wrapper passing the call on: look past it
        if caller is None or not _is_user_file(caller.f_code.co_filename):
            return []
        loc, glb = caller.f_locals, caller.f_globals
        args = _call_arguments(caller.f_code, caller.f_lasti, frame.f_code)
        how = args.get(argname) if args else None
        assigned, sure = False, 'inferred'
        if how is None:                           # the call cannot be read: every name in the call expression
            names = _expression_names(caller.f_code, caller.f_lasti)
        elif how[0] == 'expr':
            names = how[1]
        else:
            var, code = how[1], caller.f_code
            if var not in code.co_varnames[code.co_argcount + code.co_kwonlyargcount:] or loc.get(var) is not v:
                return []                         # a parameter or a global passed on: a plain input
            names, sure, alternatives = _assigned_from(code, var, caller.f_lasti) or ((), 'inferred', ())
            if sure == 'potential' and self._alternatives_agree(alternatives, loc, glb):
                sure = 'inferred'          # `var` is bound, so one of them ran; all come from the same steps
            assigned = True
        named = [(k, loc[k] if k in loc else glb[k]) for k in names if k in loc or k in glb]
        if not assigned and any(val is v for _, val in named):
            return []                             # passed by name: a plain input, not built by the expression
        known, outside, seen = [], [], set()
        for k, val in named:
            if val is None or (how is None and id(val) in direct) or id(val) in seen or not _safe_is_data(val):
                continue
            seen.add(id(val))
            src = self._origin(val) or self._view_of(val)
            (known if src is not None else outside).append((k, val, src))
        if assigned:                              # a local made in the calling step from recorded data
            if not known:
                return []
            if st is not None:
                note = f'{how[1]}: made in {caller.f_code.co_name} from ' + \
                    ', '.join(dict.fromkeys(s.name for _, _, s in known)) + ' by code that cannot be watched' + \
                    ('' if sure == 'inferred' else ' (one of these: an assignment that may not have run)')
                if note not in st.unresolved:
                    st.unresolved.append(note)
            return [(src, val, sure) for _, val, src in known]
        docks = not (self.review and self._stack)  # review: data made inside a step stays that step's, as before
        if not known and not docks:
            return []
        return [(src, val, 'inferred') for _, val, src in known] + \
            [(self._new_input(val, k), val, 'inferred') for k, val, _ in outside if docks]

    def _alternatives_agree(self, alternatives, loc, glb) -> bool:
        """True when every assignment that may have given a local its value is a plain one (no unpacking) and builds
        it from the same recorded steps, so which of them ran does not change where the value came from."""
        seen = None
        for names, exact in alternatives:
            if not exact:
                return False
            steps = set()
            for k in names:
                val = loc[k] if k in loc else glb.get(k)
                if val is not None and _safe_is_data(val):
                    src = self._origin(val) or self._view_of(val)
                    if src is not None:
                        steps.add(src.id)
            if not steps or (seen is not None and steps != seen):
                return False
            seen = steps
        return seen is not None

    def _new_input(self, v, argname):
        """The loading dock of data that came from outside the recording."""
        stream = ('stream', argname, type(v).__name__, len(getattr(v, 'shape', ())))
        st = self._inputs.get(stream)                  # the same variable again: the next batch of one stream
        if st is None:
            st = self.F.add_station(name=argname, qualname='input', kind='input', role='input', confidence=1.0,
                                    recognized_by='trace', params=dict(value=describe_data(v)))
            self._inputs[stream] = st
        self._inputs[id(v)] = st
        self._keep.append(v)
        return st

    def _named_source(self, st, v, frame):
        """A function that only makes data (``y = make_series()``) is shown as the loading dock of each variable it
        fills: the first output renames it, further outputs get their own dock."""
        docks = self._sources.get(st.id)
        if docks is None:
            return st
        hit = docks.get(id(v))
        if hit is not None:
            return hit
        var = _caller_name(v, frame) if frame is not None else None
        if not var:
            return st
        if not docks:
            st.name = var
            new = st
        else:
            new = self.F.add_station(name=var, qualname=st.qualname, kind=st.kind, role=st.role,
                                     confidence=st.confidence, recognized_by=st.recognized_by, parent=st.parent)
        docks[id(v)] = new
        self._keep.append(v)
        return new

    def _produced(self, v) -> bool:
        """True when `v` itself (not an earlier object that had the same id) has a recorded producer."""
        hit = self._producer.get(id(v))
        if hit is None:
            return False
        obj = hit[0]() if isinstance(hit[0], weakref.ref) else hit[0]
        return obj is v

    def _view_of(self, v):
        """The producer whose output shares memory with `v` (newest first), if any."""
        mine = _buffers(v)
        if not mine:
            return None
        for ref, st in reversed(self._bufs):
            a = ref()
            if a is not None and any(b is not a and _np.may_share_memory(a, b) for b in mine):
                return st
        return None

    def _on_return(self, call, value, raised=False):
        t = time.perf_counter() - self._t0
        while self._stack and self._stack[-1] is not call:          # unwind calls left open by exceptions
            self._stack.pop()
        if self._stack:
            self._stack.pop()
        st = call.station
        if call.parent is not None:
            call.parent.last = st
        for x in (st, call.owner):
            if x is not None:
                c = x.calls.setdefault(call.method, dict(count=0, seconds=0.0))
                c['count'] += 1
                c['seconds'] = round(c['seconds'] + t - call.start, 6)
        if call.inv is not None:
            call.inv['seconds'] = round(t - call.start, 6)
        for v, before in call.checks:                               # inputs it changed in place
            now = _fingerprint(v)
            if now is not None:
                self._budget -= now[1]
                if now[0] != before:
                    self._mutated(v, st)
                    if call.inv is not None:
                        call.inv['outputs'].append(dict(port=None, artifact=self._artifact_of(v), in_place=True))
        if raised:
            st.raised += 1
            self._event(t, 'exit', st.id, call.method, dict(raised=True))
            return
        outs = [value] if is_data(value) else [x for x in value if is_data(x)] if isinstance(value, (tuple, list)) \
            and len(value) <= 64 else []
        if not outs and type(value).__module__.startswith('torch') and getattr(value, 'shape', None) == () and \
                id(value) not in self._producer:
            self._producer[id(value)] = (weakref.ref(value), st, 'tensor scalar')
        if outs and st.kind == 'function' and not call.inputs and not call.closed and call.last is None and \
                st.id not in self._sources and \
                (st.role == 'unknown' or (st.role == 'input' and not st.recognized_by.startswith('library'))):
            if st.role == 'unknown':                                   # takes no data, returns data: a data source
                st.role, st.confidence, st.recognized_by = 'input', CONFIDENCE['behaviour'], 'behaviour'
            self._sources[st.id] = {}
        bundle = self.review and _is_bundle(value)
        if not outs and st.kind == 'function' and is_model_like(value):    # a function that returns a model
            try:
                self._made_model[id(value)] = (weakref.ref(value), st)
            except TypeError:
                self._made_model[id(value)] = (value, st)
                self._keep.append(value)
        if bundle:                                                  # review: a dict or list of dicts of arrays is data too
            outs = outs + [value]
        for v in outs:
            self._credit(v, st, call)
            if call.inv is not None and self._produced(v) and self._producer[id(v)][1] is st:
                call.inv['outputs'].append(dict(port=self._out_port(st), artifact=self._artifact_of(v)))
            if call.parent is None:
                self._root_outputs.append(v)
        if bundle:
            for m in _members(value):
                self._credit(m, st)
        if self.review and outs and call.parent is not None and call.parent.station is not st and \
                call.parent.station.kind in ('function', 'method'):       # handed back to the step that called it
            self.F.add_belt(st.id, call.parent.station.id, label=describe_data(outs[0]), found_by='return',
                            immediate=True, src_port=self._out_port(st), artifact=self._artifact_of(outs[0]))
        self._event(t, 'exit', st.id, call.method, dict(outputs=[describe_data(v) for v in outs]) if outs else {})

    def _consume(self, v, depth=0):
        try:
            self._consumed[id(v)] = weakref.ref(v)
        except TypeError:
            self._consumed[id(v)] = v
            self._keep.append(v)
        hit = self._also.get(id(v)) if depth < 3 else None
        if hit is not None and _alive(hit[0]) is v:                # what it was made from was used too
            for r in hit[2]:
                x = _alive(r)
                if x is not None:
                    self._consume(x, depth + 1)

    def _also_of(self, v):
        """Further recorded stations a library call made `v` from (its first input is the producer)."""
        hit = self._also.get(id(v))
        return hit[1] if hit is not None and _alive(hit[0]) is v else []

    def _tick(self) -> int:
        self._seq += 1
        return self._seq

    def _later_write(self, v, src):
        """(step, evidence) of the step that changed memory `v` shares, through another view, after `v` was made;
        None if none. Views whose byte ranges overlap are checked element by element when both are still alive (two
        strided views of one array may interleave without sharing an element); when that cannot be decided, the link is
        only 'potential'."""
        if not self._writes:
            return None
        made = self._made_at.get(id(v), 0) if self._origin(v) is not None else 0
        for a in _buffers(v):
            base, lo, hi = _span(a)
            for ref, wlo, whi, st, seq, wref in reversed(self._writes):
                if seq > made and ref() is base and wlo < hi and lo < whi and st is not src:
                    shared = _shares(wref, a)
                    if shared is False:
                        continue
                    return st, 'inferred' if shared else 'potential'
        return None

    def _mutated(self, v, st):
        """`st` changed `v` in place: from now on it is the step that made `v`. Other views of the same memory read
        later are linked to `st` too (as inferred: the bytes they cover may not be the ones it changed)."""
        ref = _ref(v, self._keep)
        seq = self._tick()
        self._made_at[id(v)] = seq
        for a in _buffers(v):
            base, lo, hi = _span(a)
            contiguous = bool(a.flags.c_contiguous or a.flags.f_contiguous)
            try:
                w = (weakref.ref(a), contiguous)
            except TypeError:
                w = (None, contiguous)
            try:
                self._writes.append((weakref.ref(base), lo, hi, st, seq, w))
            except TypeError:
                pass
        del self._writes[:-MAX_BUFFERS]
        self._producer[id(v)] = (ref, st, describe_data(v))
        self._via.pop(id(v), None)
        self._also.pop(id(v), None)
        self._artifact(v, st, None)                                  # a new version of the same object
        self._changed_by[id(v)] = (ref, st.name)

    def _was_consumed(self, v) -> bool:
        """True when `v` itself (not an earlier object that had the same id) was taken in by a recorded call."""
        ref = self._consumed.get(id(v))
        return ref is not None and (ref() if isinstance(ref, weakref.ref) else ref) is v

    def _credit(self, v, st, call=None):
        """Record `st` as the step that made `v`, unless a step nested deeper already did (it keeps the credit). A value
        built by library calls inside the returning step (``_via``) is that step's own output."""
        if self._produced(v):
            hit = self._via.get(id(v))
            if call is None or hit is None:
                return
            c = hit[1]
            while c is not None and c is not call:
                c = c.parent
            if c is None:
                return
        try:
            ref = weakref.ref(v)
        except TypeError:
            ref = v
            self._keep.append(v)
        self._producer[id(v)] = (ref, st, describe_data(v))
        self._made_at[id(v)] = self._tick()
        self._via.pop(id(v), None)
        self._artifact(v, st, self._out_port(st))
        for a in _buffers(v):                               # outlives the output: views keep its memory alive
            while isinstance(a.base, _np.ndarray):          # the allocation itself, which views point to
                a = a.base
            try:
                self._bufs.append((weakref.ref(a), st))
            except TypeError:
                pass
        del self._bufs[:-MAX_BUFFERS]

    def _origin(self, v):
        """The station that made `v` or brought it in, if it was recorded (no view search)."""
        if self._produced(v):
            return self._producer[id(v)][1]
        return self._inputs.get(id(v))          # inputs are kept alive, so their ids stay unique

    def _state_reads(self, frame, obj, st, t, name):
        """Review: data a method reads from its own object (``self._obs``), stored there by an earlier step."""
        d = _stored(obj)
        if not d:
            return
        for k, sure in _reads(frame.f_code)['self']:
            v = d.get(k)
            if v is None or not (_safe_is_data(v) or _is_bundle(v)):
                continue
            src = self._origin(v)
            if src is not None and src.id != st.id and not self._is_ancestor(src):
                self.F.add_belt(src.id, st.id, label=f'self.{k}: {describe_data(v)}' +
                                ('' if sure == 'observed' else ' (read on a branch; may not have run)'),
                                found_by='trace', evidence=sure)
                self._event(t, 'flow', st.id, name, dict(src=src.id))

    def _closure_reads(self, frame, st, t, name) -> bool:
        """Data a nested function reads from the function around it. True when there is any; in review mode each
        recorded one gets a belt from the step that made it."""
        if not frame.f_code.co_freevars:
            return False
        loc, found = frame.f_locals, False
        for k, sure in _reads(frame.f_code)['closure']:
            v = loc.get(k)
            if v is None or not _safe_is_data(v):
                continue
            found = True
            src = self._origin(v) if self.review else None
            if src is not None and src.id != st.id and not self._is_ancestor(src):
                self.F.add_belt(src.id, st.id, label=f'closure {k}: {describe_data(v)}', found_by='trace', evidence=sure)
                self._event(t, 'flow', st.id, name, dict(src=src.id))
        return found

    def _global_reads(self, frame, st, t, name) -> bool:
        """Data a function of your code reads from a module-level variable. Made by a recorded step during the
        recording: a belt from that step, and True (the function is then not a data source). A constant that existed
        before the recording (``SHAPE = np.array(...)`` at import) is part of the code: listed on the function."""
        glb, found = frame.f_globals, False
        for k, sure in _reads(frame.f_code)['global']:
            v = glb.get(k)
            if v is None or not _safe_is_data(v):
                continue
            src = self._origin(v) or self._view_of(v)
            if src is None:
                st.params.setdefault(f'reads {k}', describe_data(v))
                continue
            found = True
            if src.id != st.id and not self._is_ancestor(src):
                self.F.add_belt(src.id, st.id, label=f'global {k}: {describe_data(v)}', found_by='trace', evidence=sure)
                self._event(t, 'flow', st.id, name, dict(src=src.id))
            self._consume(v)
        return found

    def _lib_lineage(self, frame):
        """Review: a library call made directly from your code (``days[ok].assign(...)``) on recorded data. Its result
        keeps the step that made that data, noted as made in the calling step."""
        code, back = frame.f_code, frame.f_back
        if back is None or code.co_name.startswith('<') or _is_user_file(code.co_filename) or \
                not _is_user_file(back.f_code.co_filename):
            return
        loc, n, flags = frame.f_locals, code.co_argcount + code.co_kwonlyargcount, code.co_flags
        vals = [loc.get(k) for k in code.co_varnames[:n]]
        if flags & 0x04 and isinstance(loc.get(code.co_varnames[n]), tuple):
            vals += list(loc[code.co_varnames[n]])
        if flags & 0x08:
            kw = loc.get(code.co_varnames[n + bool(flags & 0x04)])
            vals += list(kw.values()) if isinstance(kw, dict) else []
        srcs, ings = [], []
        for v in vals:
            src = None if v is None else self._origin(v)
            if src is not None:
                ings.append(v)
                for x in [src] + self._also_of(v):      # what that value was made from counts too (merge, then assign)
                    if x not in srcs:
                        srcs.append(x)
        if srcs:
            self._derive[id(frame)] = (srcs, ings, self._stack[-1] if self._stack else None)

    def _derived(self, value, srcs, ings, call):
        if (is_data(value) or _is_bundle(value)) and not self._produced(value):
            self._credit(value, srcs[0])
            self._via[id(value)] = (call.station.name if call is not None else 'your script', call)
            self._also[id(value)] = (_ref(value, self._keep), srcs[1:], [_ref(x, None) for x in ings])

    def _event(self, t, typ, sid, method, info):
        self._seen += 1
        if len(self.F.events) < self.max_events:
            self.F.events.append(Event(t=round(t, 6), type=typ, station=sid, method=method, info=info))
        else:
            self._dropped += 1

    # ---------------------------------------------------------------- finishing
    def _finish(self):
        F = self.F
        S = lambda sid: F.stations[int(sid[1:])]  # noqa: E731
        # results leaving the run: outputs of top-level calls that no recorded call consumed
        out_st = None
        for v in self._root_outputs:
            hit = self._producer.get(id(v))
            if self._was_consumed(v) or hit is None or not self._produced(v):
                continue
            if out_st is None:
                out_st = F.add_station(name='results', qualname='output', kind='input', role='output', confidence=1.0,
                                       recognized_by='trace')
            F.add_belt(hit[1].id, out_st.id, label=hit[2], found_by='trace', immediate=True,
                       src_port=self._out_port(hit[1]), artifact=self._artifact_of(v))
        # the inspector on the top-level objects: step names, containers, roles that depend on children
        w = Walker(Factory(mode='blueprint'), self.labels, self.safe_to_build)
        for o in self._roots:
            w.walk(o)
        group_of = {}
        for oid, bs in w.by_obj.items():
            st = self._by_id.get(oid)
            if st is None:
                continue
            if bs.parent is not None:
                st.name = bs.name                                  # step name given by its container
            if bs.confidence >= st.confidence:                     # the inspector also knows the children
                st.role, st.family, st.confidence, st.recognized_by = bs.role, bs.family, bs.confidence, bs.recognized_by
        for g in w.F.groups:
            owner = next((self._by_id[i] for i, s in w.by_obj.items() if s.id == g.station and i in self._by_id), None)
            members = [self._by_id[i] for i, s in w.by_obj.items() if s.parent == g.id and i in self._by_id]
            if owner is None or not members:
                continue
            ng = F.add_group(owner, loop=g.loop)
            group_of[owner.id] = ng
            for m in members:
                if m.id not in ng.members:
                    m.parent = ng.id
                    ng.members.append(m.id)
        if self.review:
            self._not_run(w)
        # stations nested by call that no container claimed: grouped under the calling station
        for st in F.stations:
            if st.parent is not None and not st.parent.startswith('g'):
                g = group_of.get(st.parent)
                if g is None:
                    g = group_of[st.parent] = F.add_group(S(st.parent))
                g.members.append(st.id)
                st.parent = g.id
        # repetitions seen in the run
        for g in F.groups:
            owner = S(g.station)
            fits = max((S(m).calls.get('fit', {}).get('count', 0) for m in g.members), default=0)
            if owner.role == 'search' and fits > 1:
                g.loop = dict(kind='search_trials', count=fits, **({'folds': g.loop['folds']} if g.loop and 'folds' in g.loop else {}))
        neural_blocks(F)
        self._controls()
        if self.review:
            self._review_finish()
        if self._dropped:
            F.meta['sampling'] = dict(dropped_events=self._dropped)
        F.meta['coverage'] = dict(
            events_seen=self._seen, events_kept=len(F.events), events_dropped=self._dropped,
            other_threads=len(self._threads),
            inplace_unchecked=self._unchecked,
            invocations_kept=len(F.invocations), invocations_dropped=self._inv_dropped,
            artifacts_kept=len(F.artifacts), artifacts_dropped=self._art_dropped,
            scope='calls in the thread that started the recording; threads started earlier and other processes are '
                  'not seen; code that cannot be watched (C functions) is only seen through its inputs and outputs',
            adapters=_adapters.used(F.stations), adapter_errors=_adapters.errors()[self._adapter_errors:])
        _libraries(F)

    def _method_station(self, owner, name):
        """A method as a step: inside the method of the same object that called it, else inside its object."""
        base = ('method', owner.id, name)
        again = self._running(base)
        if again is not None:
            return again                                  # recursion: stays in the running method
        top = self._stack[-1] if self._stack else None
        parent = top.station.id if top is not None and top.owner is owner else owner.id
        key = base + (parent,)                            # one station per calling step, like functions
        st = self._keyed.get(key)
        if st is None:
            st = self._keyed[key] = self.F.add_station(name=name, qualname=f'{owner.qualname}.{name}', kind='method',
                                                       parent=parent)
            self._base[st.id] = base
        return st

    def _not_run(self, w):
        """Review: parts of a recorded object that exist but were never called in this run (shown greyed)."""
        owner_of = {g.id: g.station for g in w.F.groups}
        obj_of = {s.id: oid for oid, s in w.by_obj.items()}
        made = {}
        for oid, bs in w.by_obj.items():                       # walker order: parents before their parts
            if oid in self._by_id or bs.parent is None:
                continue
            pid = obj_of.get(owner_of.get(bs.parent))
            parent = self._by_id.get(pid) or made.get(pid)
            if parent is None:
                continue
            st = self.F.add_station(name=bs.name, qualname=bs.qualname, kind='object', role=bs.role, family=bs.family,
                                    confidence=bs.confidence, recognized_by=bs.recognized_by, params=bs.params,
                                    changed=bs.changed, defaults_unknown=bs.defaults_unknown, parent=parent.id, ran=False)
            made[oid] = st

    def _review_finish(self):
        """Review: final settings of objects caught while being built, and helpers folded into their callers."""
        F = self.F
        F.meta['review'] = True
        for sid, o in self._objs.items():
            st = F.station_by_id(sid)
            st.params, st.changed, st.defaults_unknown = read_settings(o, self.safe_to_build)
            if st.calls and set(st.calls) <= {'__init__'}:
                st.ran = False                                  # built, never used
        up = {m: g.station for g in F.groups for m in g.members}

        def inside(a, b):                                       # a is drawn inside b
            while a in up:
                a = up[a]
                if a == b:
                    return True
            return False
        F.belts[:] = [b for b in F.belts if b.found_by != 'trace' or not inside(b.src, b.dst)]   # returns to a caller
        touched = {x for b in F.belts if b.found_by != 'return' for x in (b.src, b.dst)}
        rooms = {g.station: g.members for g in F.groups if g.members}
        steps = ('function', 'method')
        for sid in list(touched):                               # an object whose methods move data is part of the flow
            x = sid
            while F.station_by_id(x).kind == 'method' and x in up:
                x = up[x]
            if x != sid and F.station_by_id(x).kind == 'object':
                touched.add(x)

        def helper(st):
            """A step that moves no data (or a private utility function), or a settings object with no role."""
            if st.parent is None or st.confidence >= 0.5:
                return False
            if any(not F.station_by_id(m).minor for m in rooms.get(st.id, ())):
                return False                                    # holds a visible step
            if st.kind == 'method' and not any(not F.station_by_id(m).minor for m in rooms.get(st.id, ())):
                return True                                     # a method doing its work itself: listed on its object
            if st.kind in steps:
                caller = F.station_by_id(up[st.id]) if st.id in up else None
                delegate = st.name.startswith('_') and caller is not None and caller.kind in steps and \
                    len(rooms.get(caller.id, ())) == 1             # the one private helper its caller hands work to
                return st.id not in touched or delegate or (st.kind == 'function' and st.name.startswith('_')
                                                            and st.id not in rooms)
            return st.kind == 'object' and st.role == 'unknown' and st.id not in touched

        for st in reversed(F.stations):                         # parts before the rooms that hold them
            st.minor = helper(st)
        for st in reversed(F.stations):                         # a room is decided after all its parts
            st.minor = helper(st)

    def _controls(self):
        """Links that carry no data: an optimizer updates a network's weights; a scheduler sets an optimizer's rate."""
        objs = self._objs
        nets = [(sid, o) for sid, o in objs.items() if _torch.is_module(o) and self.F.stations[int(sid[1:])].role == 'model']
        for sid, o in objs.items():
            if _torch.is_optimizer(o):
                for nid, net in nets:
                    if _torch.updates(o, net):
                        self.F.add_belt(sid, nid, label='updates weights', found_by='control')
            opt = getattr(o, 'optimizer', None)
            if opt is not None and _torch.is_optimizer(opt) and not _torch.is_optimizer(o):
                for oid, x in objs.items():
                    if x is opt:
                        self.F.add_belt(sid, oid, label='sets learning rate', found_by='control')


def record(labels: dict | None = None, max_events: int = 20000, hide_internals: bool = True,
           user_packages=(), review: bool = False, safe_to_build=(), max_invocations: int = 5000) -> Recording:
    """Record a training or inference run.

    Example::

        with dessertfab.record() as rec:
            model.fit(X, y)
            y_hat = model.predict(X_test)
        print(rec.factory.summary())

    Parameters
    ----------
    labels : dict, optional
        Your own roles: {class, function, name or 'module.Class': {'role': ..., 'family': ..., 'name': ...}}.
    max_events : int, default=20000
        Events kept for the animation; later events are counted but not stored.
    hide_internals : bool, default=True
        Leave out what happens inside a library model or transformer (the trees of a forest, helper encoders).
        Containers (pipelines, unions, column routing, stacking, searches) are always opened.
    user_packages : str or iterable of str, optional
        Installed packages (editable installs included) whose code should count as yours, so that their functions
        and classes are recorded like a script's. By default only code that is not part of an installed package
        (scripts, notebooks, local modules) is yours.
    review : bool, default=False
        Review mode, for reading how code works: every method of your own objects is recorded (private ones too),
        data made inside a step is credited to it, small helpers are folded into the step that calls them (shown at
        detail level 3), and parts of a model that exist but did not run are shown greyed. Combine with
        ``user_packages`` to review an installed package.
    safe_to_build : iterable of classes, optional
        Classes that dessertfab may build once with no arguments, to learn the defaults of settings they take through
        ``**params``. Nothing is built otherwise: those settings are listed in ``Station.defaults_unknown``.
    max_invocations : int, default=5000
        Calls kept one by one in the record (``factory.invocations``: which port took or gave which artifact, and how
        long the call took). Further calls are still counted per method; ``coverage['invocations_dropped']`` says how
        many were not kept one by one. Up to four times as many artifacts (descriptions of values, never the values)
        are kept.

    What the recording could not see is listed in ``factory.meta['coverage']``: events left out of the animation,
    threads started during the recording that ran your code (only the recording thread is traced), and inputs too
    large to check for changes made in place. Calls that ended by raising an exception are counted in
    ``Station.raised``.
    """
    return Recording(labels, max_events, hide_internals, user_packages, review, safe_to_build, max_invocations)


def _bind_wrapped(frame, fn):
    """The arguments of a wrapper frame named by the function it wraps, or None when they don't bind."""
    code = frame.f_code
    n = code.co_argcount + code.co_kwonlyargcount
    loc = frame.f_locals
    args = loc.get(code.co_varnames[n]) if code.co_flags & 0x04 else ()
    kw = loc.get(code.co_varnames[n + bool(code.co_flags & 0x04)]) if code.co_flags & 0x08 else {}
    if not isinstance(args, tuple) or not isinstance(kw, dict):
        return None
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kw)
    except (TypeError, ValueError):
        return None
    out = {}
    for k, v in bound.arguments.items():
        kind = bound.signature.parameters[k].kind
        if kind is inspect.Parameter.VAR_KEYWORD and isinstance(v, dict):
            out.update(v)
        elif kind is inspect.Parameter.VAR_POSITIONAL and isinstance(v, tuple):
            out.update({f'{k}[{i}]': x for i, x in enumerate(v)})
        else:
            out[k] = v
    return out
