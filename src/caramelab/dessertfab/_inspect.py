"""Inspector: the intended structure of fitted objects and their parts."""
from __future__ import annotations

import sys

from . import _adapters, _files, _safe, _static, _torch
from ._sources import resolve
from ._graph import Factory
from ._params import _stored, read_settings
from ._roles import is_model_like, recognize

MAX_DEPTH = 8
MAX_CHILDREN = 50


def _sk_children(o):
    """Children of known scikit-learn containers: (list of (name, child), arrangement) or None."""
    cls = type(o).__name__
    if cls == 'Pipeline':
        return [(n, e) for n, e in o.steps if is_model_like(e)], 'sequence'
    if cls == 'FeatureUnion':
        return [(n, e) for n, e in o.transformer_list if is_model_like(e)], 'parallel'
    if cls == 'ColumnTransformer':
        lst = getattr(o, 'transformers_', None) or o.transformers
        return [(n, t) for n, t, _ in lst if is_model_like(t)], 'parallel'
    if cls.startswith(('Stacking', 'Voting')):
        named = [(n, e) for n, e in o.estimators if is_model_like(e)]
        fitted = getattr(o, 'estimators_', None)
        if fitted is not None and len(fitted) == len(named):
            named = [(n, f) for (n, _), f in zip(named, fitted)]
        final = getattr(o, 'final_estimator_', None) or getattr(o, 'final_estimator', None)
        if final is not None and is_model_like(final):
            return named + [('final_estimator', final)], 'stack'
        return named, 'parallel'
    if cls.endswith('SearchCV'):
        best = getattr(o, 'best_estimator_', None)
        return ([('best_estimator', best)] if best is not None else [('estimator', o.estimator)]), 'single'
    return None


def _fitted(o, k, v):
    """The fitted copy of a child given as a setting: `regressor_` for `regressor`, or the model inside a list of
    fitted wrappers (`calibrated_classifiers_[0].estimator`); the setting itself when there is none."""
    f = getattr(o, k + '_', None)
    if is_model_like(f):
        return f
    for a, x in vars(o).items():
        if a.endswith('_') and not a.startswith('_') and isinstance(x, list) and x:
            inner = getattr(x[0], 'estimator', None)
            if inner is not None and type(inner) is type(v):
                return inner
    return v


def _loop(o):
    return _adapters.loop(o)


_INERT = (str, int, float, bool, type(None))


def _key_label(k, i) -> str:
    """A dict key as text, only when it is an exact str, int, float, bool or None (their repr is Python's own); any
    other key is named by its type and position, never formatted: its repr could be the user's code."""
    if _safe.is_one_of(type(k), _INERT):
        return repr(k)
    return f'<{_safe.name(type(k))} {i}>'


def children(o, public_only: bool = False):
    """(list of (name, child), arrangement): the parts of a container or of any object holding models.
    public_only: leave out models kept in private attributes (``_engine``): a library's implementation details."""
    hit = _adapters.children(o)                       # an adapter that knows this library (sklearn, torch, yours)
    if hit is not None:
        return hit
    out = []
    for k, v in list(_stored(o).items()):
        if type(k) is not str or k.startswith('__') or (public_only and k.startswith('_')):
            continue
        if is_model_like(v):
            out.append((k, v))
        elif _safe.is_one_of(type(v), (list, tuple)):                      # exact types: a subclass's iteration is the user's code
            out += [(f'{k}[{i}]', x) for i, x in enumerate(v) if is_model_like(x)]
        elif type(v) is dict:
            out += [(f'{k}[{_key_label(kk, i)}]', x) for i, (kk, x) in enumerate(v.items()) if is_model_like(x)]
        if len(out) > MAX_CHILDREN:
            break
    return out, 'parallel'


class Walker:
    """Adds an object tree to a Factory; remembers which station each object became (by identity)."""

    def __init__(self, factory: Factory, labels=None, safe_to_build=()):
        self.F, self.labels, self.safe_to_build = factory, labels, tuple(safe_to_build or ())
        self.by_obj: dict[int, object] = {}       # id(obj) -> Station
        self._keep = []                            # keeps walked objects alive so ids stay unique
        self.keys: set = set()                     # stable logical keys given so far (see compare)

    def walk(self, o, name=None, parent=None, depth=0, owner_key=None):
        if id(o) in self.by_obj:
            return self.by_obj[id(o)]
        cls = type(o)
        cname = _safe.name(cls)
        hooked = _safe.hooked(cls)
        if hooked:                     # reading it would run its code: its class name only, nothing else
            params, changed, unknown = {}, [], []
        else:
            params, changed, unknown = read_settings(o, self.safe_to_build)
        st = self.F.add_station(name=name or cname, qualname=f'{_safe.module(cls)}.{_safe.qualname(cls)}',
                                kind='object', params=params, changed=changed, defaults_unknown=unknown, parent=parent)
        key = st.qualname if owner_key is None else f'{owner_key}/{name or cname}'
        n, base = 2, key
        while key in self.keys:                    # the same name twice in one container: numbered, in order
            key, n = f'{base}~{n}', n + 1
        self.keys.add(key)
        st.extra['key'] = key
        self.by_obj[id(o)] = st
        self._keep.append(o)
        if hooked:
            st.role, st.family, st.confidence, st.recognized_by = 'unknown', None, 0.0, 'opaque'
            st.extra.update(opaque=True, inventory='opaque', code=None, fitted=None)
            st.unresolved = ['its class (or metaclass) runs its own code when its attributes are read: not read']
            return st
        kids, arrangement = children(o)
        odd = sorted({n.split('[<', 1)[0] for n, _ in kids if '[<' in n})
        if odd:
            st.unresolved = list(st.unresolved) + [
                f'parts kept in {", ".join(odd)} under keys that are not plain text or numbers: the keys are not read '
                '(showing them could run their code); the parts are named by key type and position']
        if depth >= MAX_DEPTH or len(kids) > MAX_CHILDREN:
            st.extra['inventory'] = 'limited'      # parts left out: what is missing here is unknown, not removed
            kids = kids[:MAX_CHILDREN] if depth < MAX_DEPTH else []
        members, members_by_kid = [], []
        if kids:
            g = self.F.add_group(st, loop=_loop(o))
            for cname, child in kids:
                cs = self.walk(child, cname, g.id, depth + 1, key)
                members_by_kid.append(cs)
                if cs.parent == g.id and cs.id not in g.members:   # one object under two names: one member
                    g.members.append(cs.id)
                    members.append(cs)
            if arrangement == 'sequence':
                for a, b in zip(members, members[1:]):
                    self.F.add_belt(a.id, b.id, found_by='structure')
            elif arrangement == 'stack' and len(members) >= 2:
                for a in members[:-1]:
                    self.F.add_belt(a.id, members[-1].id, label='predictions', found_by='structure')
        private = not _torch.is_module(o)       # models kept in private attributes are implementation, not design
        n_models = sum(m.role in ('model', 'combine', 'route') and not (private and k.startswith('_'))
                       for (k, _), m in zip(kids, members_by_kid))
        lab = recognize(o, n_model_children=n_models, overrides=self.labels)
        st.role, st.family, st.confidence, st.recognized_by = lab['role'], lab['family'], lab['confidence'], lab['recognized_by']
        if lab.get('name') and name is None:
            st.name = lab['name']
        st.dessert = lab.get('dessert')
        return st


def blueprint(obj, labels: dict | None = None, *, trusted: bool = False,
              storage_options: dict | None = None, safe_to_build=(), source: bool = True,
              user_packages=(), docs: bool = True) -> Factory:
    """The factory of a fitted (or unfitted) model, pipeline or function, from its structure alone, without running it.

    Parameters
    ----------
    obj : object, function or str
        A model or pipeline in memory (scikit-learn, or any object whose attributes hold models); a function of your
        own (its source is read: the helpers it calls, their docstrings and links); a model loaded with
        ``mlflow.pyfunc.load_model``; or where a model is stored: an MLflow URI (``runs:/<run>/model``,
        ``models:/<name>/<version>``, ``models:/<name>@<alias>``), a folder holding an MLflow model (local or
        ``s3://``, ``gs://``, ``abfss://``...), or a ``.pkl``/``.joblib`` file (local or in cloud storage).
    labels : dict, optional
        What you know about your own code, by class, function, name, ``module.Class`` or component key (``Model#fit``):
        ``{'role': ..., 'family': ..., 'name': ..., 'id': ..., 'stage': ..., 'block': ...}``, every field optional.
        The same as :func:`station`, without changing the code.
    trusted : bool, default=False
        Needed to load a stored model (an MLflow URI or folder, or a ``.pkl``/``.joblib`` file), because loading it
        runs code stored with the model. Without it a stored model raises ``PermissionError`` before anything is read.
        Models already in memory, including ones loaded with ``mlflow.pyfunc.load_model``, never need it.
    storage_options : dict, optional
        Passed to fsspec for cloud files (credentials, endpoint).
    safe_to_build : iterable of classes, optional
        Classes that dessertfab may build once with no arguments, to learn the defaults of settings they take through
        ``**params``. Building an object can draw random numbers, open files or change class state, so nothing is built
        unless you list it; otherwise those settings are listed in ``Station.defaults_unknown``.
    source : bool, default=True
        Read the source of your own classes and functions (never run it): their methods, the helpers they call, the
        calls, data and state between them, docstrings, stages and where each one is in the source. ``False`` draws
        objects and their settings only; their methods are then marked as not read (``inventory``), so that
        :func:`compare` reports them as unknown, not removed.
    user_packages : str or iterable of str, optional
        Installed packages whose code counts as yours, so that their source is read too (by default only code that
        is not installed is). Example: ``user_packages='mypackage'``.
    docs : bool, default=True
        Keep docstrings. ``False`` leaves every docstring out of the document (source locations are kept).

    Every component has a stable ``key`` (its class, then the names of the attributes or steps that lead to it;
    methods add ``#name``, helper functions are ``module.name``), which :func:`compare` matches on, unless you gave it
    an ``id`` with :func:`station` or ``labels``. ``inventory`` says how completely each object of your code was read:
    ``complete``, ``limited`` (some parts or methods left out), ``not read``, ``opaque`` (no source, or reading it
    would run its code), ``adapter`` (an authoritative adapter describes it) or ``library``.

    Nothing in a blueprint says anything ran: ``ran`` is null for every component.
    Where the model came from (MLflow run, signature, registered name and version) is kept in ``factory.meta``.
    """
    root_fn = obj if (_safe.is_function(obj) or _safe.is_builtin(obj)) else None
    if root_fn is None and not _safe.hooked(type(obj)):
        obj, origin = resolve(obj, trusted=trusted, storage_options=storage_options)
    else:
        origin = None
    n_errors = len(_adapters.errors())
    F = Factory(mode='blueprint')
    F.meta.pop('created', None)                   # the same model gives the same document, in any process
    if origin:
        F.meta['origin'] = origin
    if isinstance(user_packages, str):
        user_packages = (user_packages,)
    before = _files.user_packages
    _files.user_packages = before | frozenset(p.split('.')[0] for p in user_packages or ())
    try:
        W = Walker(F, labels, safe_to_build)
        if root_fn is None:
            W.walk(obj)
        if source:
            _static.Reader(F, W, labels, docs).run(root_function=root_fn)
        else:
            R = _static.Reader(F, W, labels, docs)
            if root_fn is not None:
                st = R.function_station(root_fn)
                R.queue.clear()
                st.extra.update(inventory='not read')
                st.extra.pop('code', None)
                st.source = None
            for st in F.stations:
                o = R.obj_of.get(st.id)
                if o is None or st.extra.get('inventory') == 'opaque':
                    continue
                user = _static.is_user_class(type(o))
                st.extra['doc'] = _static.doc_of(type(o), user) if docs else None
                st.extra['fitted'] = _static.fitted(o)
                st.extra['inventory'] = 'not read' if user else st.extra.get('inventory', 'library')
            R._declarations()
            for st in F.stations:
                st.extra.pop('declared_stage', None)
                st.extra.pop('declared_block', None)
            F.meta.setdefault('coverage', {}).update(source=False)
    finally:
        _files.user_packages = before
    for st in F.stations:
        st.ran = None                             # a blueprint never says anything ran
    neural_blocks(F)
    _libraries(F)
    F.meta['adapters'] = dict(used=_adapters.used(F.stations), errors=_adapters.errors()[n_errors:])
    if 'coverage' in F.meta:
        F.meta['coverage'] = F.meta.pop('coverage')   # last, where a loaded document puts it
    return F


def neural_blocks(F: Factory):
    """Your own network inside your own network is a block (a layer of it), not a second model."""
    by_group = {g.id: g.station for g in F.groups}
    S = {s.id: s for s in F.stations}
    for s in F.stations:
        owner = S.get(by_group.get(s.parent)) if s.parent else None
        if s.role == 'model' and s.family == 'neural' and owner is not None and owner.family == 'neural' \
                and owner.role in ('model', 'layer', 'pipeline'):
            s.role = 'layer'


def _libraries(F: Factory):
    """Versions of the libraries the components come from: only libraries already loaded (nothing is imported to
    find out), read from the module's own namespace."""
    for r in sorted({s.qualname.split('.')[0] for s in F.stations}):
        v = _safe.namespace(sys.modules.get(r)).get('__version__')
        if type(v) is str and v:
            F.meta['libraries'][r] = v
