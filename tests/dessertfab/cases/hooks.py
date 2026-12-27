"""Objects whose reading would run user code: properties named like dunder attributes, attribute hooks, metaclass
hooks, objects that convert themselves (repr, str, hash, iteration), and paths and dicts that hook their protocol.
Every call is recorded in HITS."""
import pathlib

from . import HITS
from .parts import Leaf


class DictPropertyTrap:
    """Its instance __dict__ is a property."""

    @property
    def __dict__(self):
        HITS.append('dict property')
        return {}

    def predict(self, x):
        return x


class Meta(type):
    def __getattribute__(cls, n):
        HITS.append('meta:' + n)
        return super().__getattribute__(n)


class MetaTrap(metaclass=Meta):
    def predict(self, x):
        return x


class ClassTrap:
    """Its __class__ is a property: isinstance() would run it."""

    @property
    def __class__(self):
        HITS.append('class property')
        return ClassTrap

    def predict(self, x):
        return x


class Proxy:
    def __getattribute__(self, n):
        HITS.append('proxy:' + n)
        return object.__getattribute__(self, n)


PROXY = Proxy()


class UsesProxy:
    """Its method refers to a module-level object with an attribute hook."""

    def predict(self, x):
        return PROXY.run(x)


class Duck:
    @property
    def to_contract(self):
        HITS.append('property to_contract')
        return lambda: {}


class Key:
    def __repr__(self):
        HITS.append('key repr')
        return 'key'

    def __str__(self):
        HITS.append('key str')
        return 'key'

    def __hash__(self):
        return 7

    def __eq__(self, other):
        HITS.append('key eq')
        return self is other


class TrapStr(str):
    def __repr__(self):
        HITS.append('str-subclass repr')
        return 'trap'

    def __lt__(self, other):
        HITS.append('str-subclass lt')
        return True


class KeyedParts:
    """Parts kept in a dict under keys of user classes."""

    def __init__(self):
        self.parts = {Key(): Leaf(), TrapStr('b'): Leaf(), 'plain': Leaf()}

    def predict(self, x):
        return x


SET_OF_OBJECTS = {Key()}


SET_OF_TRAP_STR = frozenset({TrapStr('a'), TrapStr('b')})


NESTED = ({'inner': frozenset({Key()})}, [SET_OF_TRAP_STR])


PLAIN_SET = frozenset({'b', 'a', 3})


def uses_sets(x):
    """Uses module-level sets of user objects."""
    if SET_OF_OBJECTS and SET_OF_TRAP_STR and NESTED:
        return x
    return sorted(PLAIN_SET, key=str)


class PathTrap(type(pathlib.Path())):
    def __fspath__(self):
        HITS.append('path fspath')
        return '/nonexistent/dessertfab.json'


class PathLikeTrap:
    def __fspath__(self):
        HITS.append('pathlike fspath')
        return '/nonexistent/dessertfab.json'


class DictSubclassTrap(dict):
    def items(self):
        HITS.append('dict items')
        return super().items()

    def get(self, *a):
        HITS.append('dict get')
        return super().get(*a)


class Callback:
    def __deepcopy__(self, memo):
        HITS.append('deepcopy')
        return 'converted'

    def __copy__(self):
        HITS.append('copy')
        return self

    def __str__(self):
        HITS.append('str')
        return 'fake'

    def __repr__(self):
        HITS.append('repr')
        return 'fake'

    def __eq__(self, other):
        HITS.append('eq')
        return False

    def __hash__(self):
        return 1


class NestedList(list):
    def __iter__(self):
        HITS.append('iter')
        return super().__iter__()

    def __len__(self):
        HITS.append('len')
        return super().__len__()


class NestedDict(dict):
    def get(self, *a):
        HITS.append('get')
        return super().get(*a)

    def items(self):
        HITS.append('items')
        return super().items()

    def keys(self):
        HITS.append('keys')
        return super().keys()


class KeyStr(str):
    def __hash__(self):
        HITS.append('hash')
        return str.__hash__(self)

    def __eq__(self, other):
        HITS.append('eq')
        return str.__eq__(self, other)
