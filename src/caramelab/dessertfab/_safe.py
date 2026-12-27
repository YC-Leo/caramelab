"""Reading objects and classes without running any of their code.

``getattr``, ``vars``, ``hasattr`` and even ``isinstance`` can run code the user wrote: a property called ``__dict__``
or ``__class__``, a ``__getattribute__`` or ``__getattr__`` on the class, or hooks on its metaclass. Everything here
reads through the C-level descriptors of :class:`type` and :class:`object` instead, and checks types with ``type()``.

:func:`hooked` says whether a class (or its metaclass) defines such a hook in the user's own code. dessertfab does not
read objects of such classes at all: they become opaque components (their class name only).
"""
from __future__ import annotations

import sys
import types

_T = type.__dict__
_NAME, _QUAL, _MOD = _T['__name__'], _T['__qualname__'], _T['__module__']
_MRO, _DICT = _T['__mro__'], _T['__dict__']
_MODDICT = types.ModuleType.__dict__['__dict__']
_GETSET = (types.GetSetDescriptorType, types.MemberDescriptorType)    # C-level slots: reading them runs no Python

# names whose definition in a class means that reading its instances (or isinstance on them) can run its code
_INSTANCE_HOOKS = ('__getattribute__', '__getattr__', '__class__', '__dict__')
# names whose definition in a metaclass means that reading the class (or isinstance against it) can run its code
_META_HOOKS = ('__getattribute__', '__getattr__', '__instancecheck__', '__subclasscheck__', '__mro__', '__module__',
               '__name__', '__qualname__', '__dict__', '__class__', '__doc__', '__bases__', 'mro')


def is_class(v) -> bool:
    return issubclass(type(v), type)


def is_one_of(t, types_) -> bool:
    """Whether ``t`` is one of ``types_``, by identity only. ``t in types_`` would call the equality of ``t``'s
    metaclass, which can be the user's code (and can claim to equal anything)."""
    return any(t is x for x in types_)


def index_of(t, types_) -> int:
    """The position of ``t`` in ``types_``, by identity only (see :func:`is_one_of`)."""
    for i, x in enumerate(types_):
        if t is x:
            return i
    raise ValueError('not one of the types')


def name(cls) -> str:
    try:
        return _NAME.__get__(cls)
    except Exception:
        return '?'


def qualname(cls) -> str:
    try:
        return _QUAL.__get__(cls)
    except Exception:
        return name(cls)


def module(cls) -> str:
    try:
        m = _MOD.__get__(cls)
    except Exception:
        return ''
    return m if type(m) is str else ''


def mro(cls) -> tuple:
    try:
        m = _MRO.__get__(cls)
    except Exception:
        return (cls,)
    return m if type(m) is tuple else (cls,)


def cdict(cls) -> dict:
    """The class's own namespace (a read-only mapping), never through its metaclass."""
    try:
        return _DICT.__get__(cls)
    except Exception:
        return {}


def lookup(cls, attr, default=None):
    """`attr` as defined in the class or a base class (the raw descriptor, nothing called)."""
    for k in mro(cls):
        d = cdict(k)
        if attr in d:
            return d[attr]
    return default


def module_dict(modname: str) -> dict:
    mod = sys.modules.get(modname)
    if mod is None or not issubclass(type(mod), types.ModuleType):
        return {}
    try:
        d = _MODDICT.__get__(mod)
    except Exception:
        return {}
    return d if type(d) is dict else {}


def module_file(modname: str) -> str | None:
    f = module_dict(modname).get('__file__')
    return f if type(f) is str and f else None


def instance_dict(o):
    """The instance's own attribute dictionary, or None when reading it would run the class's code (a ``__dict__``
    property). Objects without one (slots) give {}."""
    for k in mro(type(o)):
        d = cdict(k)
        if '__dict__' in d:
            desc = d['__dict__']
            if not is_one_of(type(desc), _GETSET):
                return None
            try:
                v = desc.__get__(o)
            except Exception:
                return {}
            return v if type(v) is dict else {}
    return {}


def _user(cls) -> bool:
    from . import _files
    f = module_file(module(cls))
    if f is None:
        return module(cls) not in ('builtins', 'abc', 'typing', 'enum')
    return _files.is_user_file(f)


def hooked(cls) -> bool:
    """True when the user's own code of this class or its metaclass would run on ordinary reads of its objects."""
    if not is_class(cls):
        return True
    for k in mro(cls):
        if k is object or not _user(k):
            continue
        d = cdict(k)
        for h in _INSTANCE_HOOKS:
            if h in d and not (h == '__dict__' and is_one_of(type(d[h]), _GETSET)):
                return True
    meta = type(cls)
    if meta is not type:
        for k in mro(meta):
            if k is type or k is object:
                continue
            d = cdict(k)
            if _user(k) and any(h in d for h in _META_HOOKS):
                return True
    return False


def is_function(v) -> bool:
    return type(v) is types.FunctionType


def is_builtin(v) -> bool:
    return is_one_of(type(v), (types.BuiltinFunctionType, types.BuiltinMethodType))


def namespace(mod) -> dict:
    """A module's own namespace, read without its ``__getattr__``."""
    if not issubclass(type(mod), types.ModuleType):
        return {}
    try:
        d = _MODDICT.__get__(mod)
    except Exception:
        return {}
    return d if type(d) is dict else {}
