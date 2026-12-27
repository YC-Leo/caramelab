"""Adapters: how dessertfab understands a library.

An adapter says what a library's objects are (``label``), what they are made of (``children``, ``loop``), what settings
they have beyond the usual ones (``settings``) and which of its objects are data (``data``). Each capability is
optional. Adapters must not run the user's code: ``matches`` looks at the type only.

Order: adapters you register come first, then the built-in ones (scikit-learn, PyTorch, XGBoost). An adapter that
raises, or returns something of the wrong type, is switched off for that type and that capability; the error is kept in
:func:`errors` and in the factory's metadata. Dispatch per capability:

- ``label``, ``children``, ``loop``: the first matching adapter with an answer; one that fails or answers None is passed
  over for the next, then dessertfab's generic reading.
- ``settings``, ``defaults``: merged from every matching adapter; for a name given twice, the first adapter wins.
- ``data``: the first adapter whose ``data_types`` lists the type and that is not switched off for it.

Installed adapter packages are never loaded on their own: call :func:`discover` to load the ones advertised under the
``caramelab.dessertfab.adapters`` entry-point group.
"""
from __future__ import annotations

import json

from . import _safe

GROUP = 'caramelab.dessertfab.adapters'
CAPABILITIES = ('label', 'structure', 'settings', 'data')


class Adapter:
    """Base class for adapters. Override ``matches`` and the methods of the capabilities you list.

    Attributes
    ----------
    name : str
        Shown in ``recognized_by`` (``adapter:<name>``) and in error reports.
    capabilities : frozenset
        Which of ``label``, ``structure``, ``settings``, ``data`` this adapter provides.
    """

    name = 'adapter'
    capabilities: frozenset = frozenset()
    authoritative: bool = False     # True: for the user's own classes it matches, its description replaces reading
                                    # their source (by default the source is read too, and the adapter labels them)

    def matches(self, obj) -> bool:
        """True when this adapter knows `obj`. Must be cheap and must not call the object's methods."""
        return False

    def label(self, obj) -> dict | None:
        """``{'role': ..., 'family': ..., 'name': ..., 'dessert': ...}`` or None."""
        return None

    def children(self, obj):
        """(list of (name, child), arrangement) or None. Arrangement: 'sequence', 'parallel', 'stack' or 'single'."""
        return None

    def loop(self, obj) -> dict | None:
        """``{'kind': ..., 'count': ...}`` when the object repeats its parts (search trials, folds), else None."""
        return None

    def settings(self, obj) -> dict | None:
        """Extra settings to show (name -> plain value), added to those dessertfab reads itself."""
        return None

    def defaults(self, obj) -> dict | None:
        """Part of 'settings': default values of settings the constructor signature does not show (taken through
        ``**kwargs``), so dessertfab can tell which ones were changed."""
        return None

    def data(self, obj) -> str | None:
        """A short description when `obj` is data this library passes between steps (``DMatrix (100, 8)``)."""
        return None


_USER: list[Adapter] = []
_BUILTIN: list[Adapter] = []
_ERRORS: list[dict] = []
_OFF: set = set()                    # (adapter name, id(type), capability) switched off after an error
_DATA_TYPES: dict = {}               # id(type) -> (type, adapters)


def register(adapter: Adapter) -> Adapter:
    """Use `adapter` before the built-in ones (later registrations before earlier ones are not reordered: first
    registered, first asked). Returns it, so it can be used as a decorator on an instance."""
    if not isinstance(adapter, Adapter):
        raise TypeError('register an instance of dessertfab.adapters.Adapter')
    bad = set(adapter.capabilities) - set(CAPABILITIES)
    if bad:
        raise ValueError(f'unknown capabilities {sorted(bad)}; choose from {CAPABILITIES}')
    unregister(adapter.name)
    _USER.append(adapter)
    _reset()
    return adapter


def unregister(name: str) -> None:
    _USER[:] = [a for a in _USER if a.name != name]
    _reset()


def _reset():
    from . import _params
    _DATA_TYPES.clear()
    _params._DATA_KIND.clear()
    _OFF.clear()


def by_name(name: str):
    """The registered or built-in adapter called `name`, or None."""
    for a in _USER + _BUILTIN:
        if a.name == name:
            return a
    return None


def registered() -> list[str]:
    """Names of the adapters in the order they are asked."""
    return [a.name for a in _USER + _BUILTIN]


def used(stations) -> list[str]:
    """Adapters that recognised at least one of these stations."""
    return sorted({s.recognized_by.split(':', 1)[1] for s in stations
                   if s.recognized_by.startswith(('adapter:', 'library:'))})


def errors() -> list[dict]:
    """Errors raised by adapters so far: ``{'adapter', 'type', 'capability', 'error'}``."""
    return list(_ERRORS)


def discover(load: bool = False, group: str = GROUP) -> list[str]:
    """Names of installed adapters advertised under the entry-point group; with ``load=True`` each is imported and
    registered (its entry point must give an Adapter instance, class or factory). Nothing is loaded otherwise. A plugin
    that fails to load is skipped; its error is kept in :func:`errors` (capability ``load``)."""
    from importlib.metadata import entry_points
    eps = list(entry_points(group=group))
    if load:
        for ep in eps:
            try:
                obj = ep.load()
                if isinstance(obj, type):
                    obj = obj()
                elif callable(obj) and not isinstance(obj, Adapter):
                    obj = obj()
                register(obj)
            except Exception as e:                          # one broken plugin must not stop the others
                _ERRORS.append(dict(adapter=str(getattr(ep, 'name', '?')), type='', capability='load',
                                    error=f'{type(e).__name__}: {e}'[:300]))
    return [ep.name for ep in eps]


def _all():
    return _USER + _BUILTIN


def _is_children(r) -> bool:
    return isinstance(r, (tuple, list)) and len(r) == 2 and isinstance(r[1], str) and \
        isinstance(r[0], (list, tuple)) and all(isinstance(c, (tuple, list)) and len(c) == 2 and
                                                isinstance(c[0], str) for c in r[0])


# What each capability must return (None always means "no answer: ask the next adapter").
_VALID = {
    'matches': lambda r: True,
    'label': lambda r: isinstance(r, dict) and all(isinstance(k, str) for k in r),
    'children': _is_children,
    'loop': lambda r: isinstance(r, dict),
    'settings': lambda r: isinstance(r, dict) and all(isinstance(k, str) for k in r),
    'defaults': lambda r: isinstance(r, dict) and all(isinstance(k, str) for k in r),
    'data': lambda r: isinstance(r, str),
}
_CAPABILITY_OF = {'children': 'structure', 'loop': 'structure', 'defaults': 'settings'}


def _off(adapter, t, part) -> bool:
    return (adapter.name, id(t), part) in _OFF or (adapter.name, id(t), 'matches') in _OFF


def _fail(adapter, t, part, message):
    _OFF.add((adapter.name, id(t), part))
    _ERRORS.append(dict(adapter=adapter.name, type=f'{_safe.module(t)}.{_safe.qualname(t)}',
                        capability=_CAPABILITY_OF.get(part, part), error=message[:300]))
    if part in ('data', 'matches'):                          # data types are cached: ask again without this adapter
        from . import _params
        _DATA_TYPES.pop(id(t), None)
        _params._DATA_KIND.pop(id(t), None)


def _call(adapter, part, obj, fn):
    """fn(obj), or None when it raised or returned the wrong type: then the adapter is switched off for this type and
    this part (label, children, loop, settings, defaults, data) and the error is kept."""
    t = type(obj)
    if _off(adapter, t, part):
        return None
    try:
        r = fn(obj)
    except Exception as e:                                   # one adapter failing must not stop the drawing
        _fail(adapter, t, part, f'{type(e).__name__}: {e}')
        return None
    if r is None or (part == 'matches'):
        return bool(r) if part == 'matches' else None
    if not _VALID[part](r):
        _fail(adapter, t, part, f'{part} returned {type(r).__name__}, which is not what the protocol expects')
        return None
    return r


def _answers(obj, part, pool=None):
    """(adapter, answer) of every adapter, in order, that matches `obj` and gives an answer for `part`."""
    cap = _CAPABILITY_OF.get(part, part)
    for a in _all() if pool is None else pool:
        if cap in a.capabilities and not _off(a, type(obj), part) and _call(a, 'matches', obj, a.matches):
            r = _call(a, part, obj, getattr(a, part))
            if r is not None:
                yield a, r


def find(obj, capability: str, *, user_only: bool = False, builtin_only: bool = False):
    """The first adapter with this capability that matches `obj`, or None."""
    pool = _USER if user_only else _BUILTIN if builtin_only else _all()
    for a in pool:
        if capability in a.capabilities and not _off(a, type(obj), capability) and \
                _call(a, 'matches', obj, a.matches):
            return a
    return None


def label(obj, *, user_only: bool = False, builtin_only: bool = False):
    """(adapter, label dict) of the first adapter that labels `obj`; an adapter that fails or has no answer is passed
    over for the next. (None, None) when none does."""
    pool = _USER if user_only else _BUILTIN if builtin_only else _all()
    return next(_answers(obj, 'label', pool), (None, None))


def children(obj):
    """The first answer of the structure adapters that match `obj`, or None."""
    return next((r for _, r in _answers(obj, 'children')), None)


def loop(obj):
    return next((r for _, r in _answers(obj, 'loop')), None)


def settings(obj) -> dict:
    """Extra settings from every matching adapter; for a name given twice, the first adapter asked wins."""
    out = {}
    for _, got in _answers(obj, 'settings'):
        out.update({k: v for k, v in got.items() if k not in out})
    return out


def defaults(obj) -> dict:
    """Defaults from every matching adapter, merged like :func:`settings`."""
    out = {}
    for _, got in _answers(obj, 'defaults'):
        out.update({k: v for k, v in got.items() if k not in out})
    return out


def data_adapter(t: type):
    """The adapter that says objects of type `t` are data, or None. Asked in order; one switched off for `t` after an
    error is passed over."""
    hit = _DATA_TYPES.get(id(t))                   # keyed by identity: hashing a type can run its metaclass
    if hit is None or hit[0] is not t:
        hit = _DATA_TYPES[id(t)] = (t, [a for a in _all() if 'data' in a.capabilities and getattr(a, 'data_types', None)
                                        and any(_safe.module(t) == m and _safe.qualname(t) == q
                                                for m, q in a.data_types)])
    return next((a for a in hit[1] if not _off(a, t, 'data')), None)


def describe(adapter, obj):
    """The adapter's description of data `obj`, or None (an error is kept and the adapter switched off for its type)."""
    return _call(adapter, 'data', obj, adapter.data)


# ---------------------------------------------------------------- built-in adapters
class SklearnAdapter(Adapter):
    """scikit-learn: roles from the module and class, and the parts of its containers."""

    name = 'sklearn'
    capabilities = frozenset({'label', 'structure'})

    def matches(self, obj):
        return type(obj).__module__.startswith('sklearn')

    def label(self, obj):
        from ._roles import _sklearn
        t = type(obj)
        hit = _sklearn(t.__name__, t.__module__)
        return None if hit is None or hit[0] == 'unknown' else dict(role=hit[0], family=hit[1], rule='library:sklearn')

    def children(self, obj):
        from ._inspect import _sk_children, _fitted
        from ._roles import is_model_like
        hit = _sk_children(obj)
        if hit is not None:
            return hit
        if callable(getattr(obj, 'get_params', None)):
            try:
                p = obj.get_params(deep=False)
            except Exception:
                p = {}
            return [(k, _fitted(obj, k, v)) for k, v in p.items() if is_model_like(v)], 'single'
        return [], 'single'

    def loop(self, obj):
        cls = type(obj).__name__
        if cls.endswith('SearchCV') and hasattr(obj, 'cv_results_'):
            return dict(kind='search_trials', count=len(obj.cv_results_['params']),
                        folds=int(getattr(obj, 'n_splits_', 0)))
        if cls.startswith('Stacking'):
            cv = getattr(obj, 'cv', None)
            return dict(kind='cv_folds', count=cv if isinstance(cv, int) else 5)
        return None


class TorchAdapter(Adapter):
    """PyTorch: library layers and optimizers by module, your own networks as models; module trees; weight counts."""

    name = 'torch'
    capabilities = frozenset({'label', 'structure', 'settings'})

    def matches(self, obj):
        from . import _torch
        return type(obj).__module__.startswith('torch') or _torch.is_module(obj)

    def label(self, obj):
        from ._torch import role
        t = type(obj)
        if not t.__module__.startswith('torch'):
            return None                                   # your own network: recognised by its base class later
        hit = role(t.__name__, t.__module__)
        return None if hit is None or hit[0] == 'unknown' else dict(role=hit[0], family=hit[1], rule='library:torch')

    def children(self, obj):
        from . import _torch
        return _torch.children(obj) if _torch.is_module(obj) else None

    def settings(self, obj):
        from . import _torch
        return _torch.extra_params(obj)


def _num(v):
    """'0.200000003' -> 0.2, '3' -> 3; anything else unchanged."""
    if not isinstance(v, str):
        return v
    try:
        f = float(v)
    except ValueError:
        return v
    return int(f) if f.is_integer() and '.' not in v and 'e' not in v.lower() else round(f, 6)


class XGBoostAdapter(Adapter):
    """XGBoost: its scikit-learn style models and native Boosters are tree ensembles; a Booster's settings come from
    its saved configuration; ``DMatrix`` is data."""

    name = 'xgboost'
    capabilities = frozenset({'label', 'settings', 'data'})
    data_types = (('xgboost.core', 'DMatrix'), ('xgboost.core', 'QuantileDMatrix'))
    BOOSTER_SETTINGS = ('max_depth', 'learning_rate', 'subsample', 'colsample_bytree', 'min_child_weight', 'lambda',
                        'alpha', 'gamma', 'max_bin', 'grow_policy')

    def matches(self, obj):
        return type(obj).__module__.startswith('xgboost')

    def label(self, obj):
        n = type(obj).__name__
        if n == 'Booster' or n.startswith('XGB'):
            return dict(role='model', family='tree_ensemble', rule='library:xgboost')
        return None

    def settings(self, obj):
        n = type(obj).__name__
        if n == 'Booster':
            learner = json.loads(obj.save_config())['learner']
            gb = learner.get('gradient_booster', {})
            train = gb.get('tree_train_param', {})
            out = dict(objective=learner.get('objective', {}).get('name'), booster=gb.get('name'))
            out.update({k: _num(train[k]) for k in self.BOOSTER_SETTINGS if k in train})
            out.update(n_trees=obj.num_boosted_rounds(), n_features=obj.num_features())
            return {k: v for k, v in out.items() if v is not None}
        if n.startswith('XGB') and getattr(obj, '_Booster', None) is not None:
            b = obj.get_booster()
            return dict(n_trees=b.num_boosted_rounds(), n_features=b.num_features())
        return None

    def defaults(self, obj):
        if not type(obj).__name__.startswith('XGB'):
            return None
        import inspect
        out = {}
        for c in type(obj).__mro__:                       # XGBModel declares the shared settings with their defaults
            init = c.__dict__.get('__init__')
            if init is None or not c.__module__.startswith('xgboost'):
                continue
            for n, p in inspect.signature(init).parameters.items():
                if n != 'self' and p.default is not p.empty and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL):
                    out.setdefault(n, p.default)
        return out

    def data(self, obj):
        return f'{type(obj).__name__} ({obj.num_row()}, {obj.num_col()})'


class LabelAdapter(Adapter):
    """A label-only adapter made by :func:`dessertfab.register_adapter` (a predicate and a label)."""

    capabilities = frozenset({'label'})

    def __init__(self, name, predicate, lab):
        self.name, self._pred, self._label = name, predicate, dict(lab)

    def matches(self, obj):
        return bool(self._pred(obj))

    def label(self, obj):
        return dict(self._label)


_BUILTIN[:] = [SklearnAdapter(), TorchAdapter(), XGBoostAdapter()]
