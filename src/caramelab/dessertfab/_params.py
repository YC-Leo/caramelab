"""Settings of a component and which ones differ from their defaults."""
from __future__ import annotations

import dataclasses
import inspect
import re

from . import _adapters, _safe, _torch
from ._files import is_library_type

MAX_LEN = 80
_AUTH = r'auth(?:entication|orization|_?token|_?key|_?header|_?secret|_?code)?'   # auth, authorization, auth_token...; not author
SECRET_NAME = re.compile(r'(^|[_\s.-])(password|passwd|pwd|passphrase|secret|token|apikey|api_key|access_key|'
                         r'private_?key|priv_?key|signing_?key|ssh_?key|encryption_?key|session_?key|bearer|cookie|'
                         r'credentials?|' + _AUTH + r')([_\s.-]|$)', re.I)
_USERINFO = re.compile(r'(?<=://)[^/@\s]+@')
_SECRET_QUERY = re.compile(r'([?&;](?:[^=&;#]*(?:token|sig|signature|key|secret|password|passwd|credential|auth)'
                           r'[^=&;#]*)=)[^&;#]*', re.I)


_CAMEL = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')


def is_secret_name(name: str) -> bool:
    """True when a setting, constant or key name looks like a credential, in snake_case, camelCase or PascalCase
    (``api_key``, ``apiKey``, ``AuthHeader``, ``CLIENT_SECRET``); ``maxTokens`` or ``tokenizer`` are not."""
    return bool(SECRET_NAME.search(_CAMEL.sub('_', name)))


_SECRET_PAIR = re.compile(r'(\b\w*?(?:api[_-]?key|access[_-]?key|secret|token|password|passwd|pwd|credentials?|'
                          + _AUTH + r')'
                          r'\s*[=:]\s*)("[^"]*"|\'[^\']*\'|[^\s,;&]+)', re.I)
_BEARER = re.compile(r'\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+', re.I)


def redact(text: str) -> str:
    """A string with credentials hidden: ``user:password@`` in URLs, query values such as ``token=``, pairs such as
    ``api_key=...`` or ``password: ...`` and ``Bearer ...`` tokens. This catches common forms only; it is not a
    guarantee that no secret is shown."""
    text = _SECRET_QUERY.sub(r'\1***', _USERINFO.sub('***@', text))
    return _BEARER.sub(r'\1 ***', _SECRET_PAIR.sub(r'\1***', text))


_CONTAINERS = (list, tuple, dict, set, frozenset)


def _foreign_container(v) -> bool:
    """True for a list, tuple, dict or set of a user's own subclass: its protocol methods (len, iteration, items)
    may be the user's code, so it is shown by its class name only and never looked into."""
    return isinstance(v, _CONTAINERS) and not _safe.is_one_of(type(v), _CONTAINERS) and not is_library_type(type(v))


_HOOKED: dict = {}                                   # id(type) -> (type, hooked): never hashes a type


def _hooked_type(t) -> bool:
    """True when reading the class ``t`` (its name, module, bases, attributes, or isinstance against it) could run the
    user's code: a hook on the class or its metaclass. Values of such classes are named by their class only."""
    hit = _HOOKED.get(id(t))
    if hit is not None and hit[0] is t:
        return hit[1]
    got = _safe.hooked(t)
    _HOOKED[id(t)] = (t, got)
    return got


def _runs_code(t, name) -> bool:
    """True when reading `name` on an instance of the user's class `t` could run that class's code (a property, a
    custom __getattr__ or __getattribute__)."""
    if '__getattr__' in dir(t) and not is_library_type(_owner(t, '__getattr__')):
        return True
    if not is_library_type(_owner(t, '__getattribute__')):
        return True
    a = inspect.getattr_static(t, name, None)
    return a is not None and (hasattr(a, '__get__') and not isinstance(a, (staticmethod, classmethod)))


def _owner(t, name):
    for c in t.__mro__:
        if name in vars(c):
            return c
    return object


_DATA_KIND: dict = {}                                # id(type) -> (type, kind): never hashes a type
_DATA_ATTRS = ('shape', 'dtype', 'dtypes')           # what is_data and describe_data read


def is_data(v) -> bool:
    """Array-like data: NumPy arrays, pandas objects, tensors (anything with a shape and a dtype or dtypes).

    An object of the user's own class is checked without running its code: a ``shape`` property there is not read."""
    t = type(v)
    hit = _DATA_KIND.get(id(t))
    kind = hit[1] if hit is not None and hit[0] is t else None
    if kind is None and _hooked_type(t):
        kind = 'skip'
        _DATA_KIND[id(t)] = (t, kind)
    if kind is None:
        try:
            kind = 'adapter' if _adapters.data_adapter(t) is not None else \
                'read' if is_library_type(t) or not any(_runs_code(t, n) for n in _DATA_ATTRS) else 'skip'
        except Exception:
            kind = 'skip'
        _DATA_KIND[id(t)] = (t, kind)
    if kind == 'adapter':
        return True                                  # a library's own data type (xgboost.DMatrix)
    if kind == 'skip':
        return False
    shape = getattr(v, 'shape', None)
    return isinstance(shape, tuple) and len(shape) > 0 and (hasattr(v, 'dtype') or hasattr(v, 'dtypes'))


def describe_data(v) -> str:
    a = _adapters.data_adapter(type(v))
    if a is not None:
        got = _adapters.describe(a, v)
        return _short(redact(got)) if isinstance(got, str) and got else type(v).__name__
    if _foreign_container(v):
        return type(v).__name__
    if isinstance(v, dict):
        return f'dict of {len(v)}'
    if isinstance(v, (list, tuple)):
        return f'list of {len(v)} records'
    if not is_data(v):                               # e.g. a data adapter that failed and was switched off
        return type(v).__name__
    dtype = getattr(v, 'dtype', None)
    if dtype is None and hasattr(v, 'dtypes'):
        kinds = sorted({str(d) for d in v.dtypes})
        dtype = kinds[0] if len(kinds) == 1 else 'mixed'
    return f'{type(v).__name__} {dtype} {tuple(v.shape)}'


_PRIMITIVE = (type(None), bool, int, float, str)


def _short(r: str) -> str:
    return r if len(r) <= MAX_LEN else r[:MAX_LEN - 1] + '…'


def safe(v, _depth=0):
    """A JSON-safe, short representation of a setting's value. Runs none of the user's code (no ``repr``, ``str``,
    property or equality of their classes) and hides values stored under secret-looking names at any depth."""
    t = type(v)
    if v is None or _safe.is_one_of(t, (bool, int, float)):
        return v
    if _hooked_type(t):                                       # reading the class could run its code: name only
        return f'<class {_safe.name(v)}>' if _safe.is_class(v) else f'<{_safe.name(t)}>'
    if isinstance(v, str):
        return _short(redact(str.__str__(v)))               # a str subclass: its text, not its repr
    if _foreign_container(v):
        return f'<{t.__name__}>'                             # never its len, iteration or items
    if isinstance(v, (bool, int, float)):                     # numpy scalars, enums
        if not is_library_type(t):
            return f'<{t.__name__}>'
        try:
            return float(v) if isinstance(v, float) else int(v)
        except Exception:
            return f'<{t.__name__}>'
    if is_data(v):
        return describe_data(v)
    if isinstance(v, (list, tuple)) and len(v) <= 12 and all(isinstance(x, _PRIMITIVE) for x in v):
        plain = [str.__str__(x) if isinstance(x, str) else x if _safe.is_one_of(type(x), _PRIMITIVE) else safe(x) for x in v]
        return _short(redact(repr(tuple(plain) if isinstance(v, tuple) else plain)))
    if isinstance(v, dict):
        if _depth < 2 and len(v) <= 12 and all(_safe.is_one_of(type(k), (str, int)) for k in v):
            return _short(redact(repr({k: _hide(str(k), safe(x, _depth + 1)) for k, x in v.items()})))
        return f'dict of {len(v)}'
    if inspect.isfunction(v) or inspect.isbuiltin(v):
        return f'<function {getattr(v, "__name__", "?")}>'
    if isinstance(v, (list, tuple, set, frozenset)):
        return f'{t.__name__} of {len(v)}'
    if not is_library_type(t) or has_method(v, 'get_params') or has_method(v, 'fit') or has_method(v, 'forward'):
        return f'<{t.__name__}>'                 # never runs the repr of the user's own classes
    if _holds_user_values(v):
        return f'<{t.__name__}>'                 # a library wrapper around the user's objects (functools.partial)
    try:
        return _short(redact(repr(v)))
    except Exception:
        return f'<{t.__name__}>'


def _holds_user_values(v) -> bool:
    for x in list(_stored(v).values()) + [getattr(v, a, None) for a in ('args', 'keywords', 'func')
                                          if type(v).__name__ == 'partial']:
        if _foreign_container(x):
            return True
        items = x.values() if isinstance(x, dict) else x if isinstance(x, (list, tuple)) else (x,)
        if any(not isinstance(y, _PRIMITIVE) and (_hooked_type(type(y)) or not is_library_type(type(y)))
               for y in items):
            return True
    return False


def _hide(name, v):
    """A setting whose name says it holds a secret (``api_key``, ``password``, ``token``) is never shown."""
    empty = v is None or v is False or (type(v) is str and not v)      # `in` would run the user's __eq__
    return '***' if is_secret_name(name) and not empty else v


def _same(a, b) -> bool:
    """a == b, without running the user's code: a value of the user's own class only equals itself."""
    if a is b:
        return True
    if _hooked_type(type(a)) or _hooked_type(type(b)):
        return False
    if not (is_library_type(type(a)) and is_library_type(type(b))):
        return False
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple, dict, set, frozenset)) or isinstance(b, (list, tuple, dict, set, frozenset)):
        return False
    try:
        eq = a == b
        return bool(eq) if isinstance(eq, bool) else False
    except Exception:
        return False


def _signature_defaults(cls) -> dict:
    try:
        sig = inspect.signature(cls.__init__)
    except (TypeError, ValueError):
        return {}
    out = {}
    for name, p in sig.parameters.items():
        if name == 'self' or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        out[name] = p.default
    return out


_INSTANCE_DEFAULTS: dict = {}


def _allowed(cls, safe_to_build) -> bool:
    return any(isinstance(c, type) and issubclass(cls, c) for c in safe_to_build or ())


def _instance_defaults(cls) -> dict:
    """Defaults of a class whose settings come through ``**params`` (presets, config objects): the settings of an
    instance built with no arguments. Only for classes the caller listed in ``safe_to_build``: building an object can
    draw random numbers, open files or change class state, so it is never done otherwise. Empty when it cannot be
    built that way."""
    if cls not in _INSTANCE_DEFAULTS:
        out = {}
        try:
            sig = inspect.signature(cls.__init__)
            ok = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values()) and all(
                p.default is not p.empty or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)
                for n, p in sig.parameters.items() if n != 'self')
            if ok:
                out = dict(cls().get_params(deep=False))
        except Exception:
            out = {}
        _INSTANCE_DEFAULTS[cls] = out
    return _INSTANCE_DEFAULTS[cls]


def read_params(obj, safe_to_build=()) -> tuple[dict, list]:
    """(settings name -> JSON-safe value, names of settings changed from their defaults) of an object instance."""
    params, changed, _ = read_settings(obj, safe_to_build)
    return params, changed


def has_method(obj, name) -> bool:
    """True when the object has a method called `name`; for the user's own classes, found without running their code
    (a property or a custom __getattr__ is not called)."""
    t = type(obj)
    if _hooked_type(t):                                       # the class's own namespace only, through C descriptors
        a = _safe.lookup(t, name)
        return _safe.is_one_of(type(a), (staticmethod, classmethod)) or \
            (a is not None and callable(a) and type(a) is not property)
    if is_library_type(t):
        try:
            return callable(getattr(obj, name, None))
        except Exception:
            return False
    try:
        a = inspect.getattr_static(t, name, None)
    except Exception:
        return False
    if a is None:
        return callable(_stored(obj).get(name))
    return isinstance(a, (staticmethod, classmethod)) or (callable(a) and not isinstance(a, property))


def _stored(obj) -> dict:
    """The instance's own attribute dictionary, read without running any of its class's code."""
    from . import _safe
    d = _safe.instance_dict(obj)
    return d if d is not None else {}


def _simple(v) -> bool:
    return v is None or isinstance(v, (bool, int, float, str)) or \
        (type(v) is tuple and len(v) <= 12 and all(_simple(x) for x in v))


def _passive_settings(obj, defaults) -> dict:
    """Settings of an object of the user's own class, from what it stores (no get_params, properties or repr).

    Each signature argument is read from the attribute of that name (or ``_name``). When the class takes ``**params``,
    the fields of a dataclass it holds (a config object) and the simple values of a dict it holds are its settings. A
    class with a ``get_params`` but no named arguments shows its public simple attributes."""
    d = _stored(obj)
    raw = {}
    for k in defaults:
        for a in (k, '_' + k):
            if a in d:
                raw[k] = d[a]
                break
    try:
        sig = inspect.signature(type(obj).__init__)
        var_kw = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
    except (TypeError, ValueError):
        var_kw = False
    if var_kw:
        for a, v in d.items():
            if a.startswith('_'):
                continue
            if dataclasses.is_dataclass(v) and not isinstance(v, type):
                inner = _stored(v)
                raw.update({f.name: inner[f.name] for f in dataclasses.fields(v)
                            if f.name in inner and f.name not in raw and _simple(inner[f.name])})
            elif type(v) is dict and 0 < len(v) <= 64 and all(isinstance(k, str) for k in v):
                raw.update({k: x for k, x in v.items() if k not in raw and _simple(x)})
    elif not defaults and 'get_params' in dir(type(obj)):
        raw = {a: v for a, v in d.items() if not a.startswith('_') and _simple(v)}
    return raw


def trusted_class(cls, safe_to_build=()) -> bool:
    """True when dessertfab may run the class's own code to read its settings: a class from an installed library, or
    one the caller listed in ``safe_to_build``."""
    return _allowed(cls, safe_to_build) or is_library_type(cls)


def read_settings(obj, safe_to_build=()) -> tuple[dict, list, list]:
    """(settings, changed settings, settings whose default is unknown) of an object instance.

    Defaults come from the signature of ``__init__``. A setting that arrives through ``**params`` has no default there;
    it is listed as unknown, unless the class is in ``safe_to_build`` and an instance built with no arguments says.
    ``get_params`` runs only for classes of installed libraries and classes in ``safe_to_build``; the settings of
    other classes are read from what the object stores, without running its code.
    """
    cls = type(obj)
    defaults = {**_adapters.defaults(obj), **_signature_defaults(cls)}   # an adapter knows what **kwargs default to
    raw = None
    trusted = trusted_class(cls, safe_to_build)
    if trusted and callable(getattr(obj, 'get_params', None)):
        try:
            raw = obj.get_params(deep=False)
        except Exception:
            raw = None
    if raw is not None and _allowed(cls, safe_to_build):
        defaults = {**_instance_defaults(cls), **defaults}
    if raw is None:
        raw = _torch.raw_params(obj)
    if raw is None and not trusted:
        raw = _passive_settings(obj, defaults)
    if raw is None:
        d = _stored(obj)
        raw = {k: d[k] if k in d else getattr(obj, k) for k in defaults if k in d or hasattr(obj, k)}
        for k, v in list(raw.items()):            # a learned tensor where a flag was asked (torch bias=True)
            if is_data(v) and isinstance(defaults.get(k), bool):
                raw[k] = True
            elif is_data(v):
                del raw[k]
            elif _torch.is_module(v) and not _torch.is_module(defaults.get(k)):
                del raw[k]                         # a sub-layer stored under a setting's name (dropout=0.1)
    params = {k: safe(_hide(k, v)) for k, v in raw.items()}
    params.update({k: safe(_hide(k, v)) for k, v in _adapters.settings(obj).items()})   # adapters' extras
    changed = [k for k, v in raw.items()
               if k in defaults and defaults[k] is not inspect.Parameter.empty and not _same(v, defaults[k])]
    unknown = [k for k in raw if k not in defaults]
    return params, changed, unknown


def call_params(values: dict) -> dict:
    """Settings of a function call: its arguments that are not data or models (numbers, strings, short tuples)."""
    out = {}
    for k, v in values.items():
        if k in ('self', 'cls') or is_data(v) or has_method(v, 'fit') or has_method(v, 'forward'):
            continue
        if v is None or isinstance(v, (bool, int, float, str)) or (isinstance(v, tuple) and len(v) <= 8):
            out[k] = safe(_hide(k, v))
    return out
