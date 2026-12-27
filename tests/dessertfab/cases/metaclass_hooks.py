"""Types whose metaclass hooks equality, hashing and every read of the class, used as objects, constants and as the
stored settings of a model. Every call is recorded in HITS."""
import functools

from . import HITS


class EqualsNothing(type):
    """Equality, hashing and attribute access on the class itself are recorded."""

    def __eq__(cls, other):
        HITS.append('eq')
        return False

    def __ne__(cls, other):
        HITS.append('ne')
        return True

    def __hash__(cls):
        HITS.append('hash')
        return 1

    def __getattribute__(cls, name):
        if name not in ('__mro__', '__dict__', '__name__', '__qualname__', '__module__', '__class__'):
            HITS.append('getattribute:' + name)
        return type.__getattribute__(cls, name)


class EqualsEverything(EqualsNothing):
    """Claims to be equal to every type: a ``type(x) in (str, ...)`` test would accept its instances."""

    def __eq__(cls, other):
        HITS.append('eq')
        return True

    __hash__ = EqualsNothing.__hash__


class Plain(metaclass=EqualsNothing):
    pass


class Spoof(metaclass=EqualsEverything):
    def __fspath__(self):
        HITS.append('fspath')
        return 'nowhere.json'


SPOOF_CONSTANT = Spoof()


PLAIN_CONSTANT = Plain()


def uses_odd_constants(x):
    """Reads module-level objects whose types hook equality."""
    return (SPOOF_CONSTANT, PLAIN_CONSTANT, x)


class HoldsOddValues:
    """An object whose attributes and dict keys have hooked types."""

    marker = Spoof()

    def __init__(self):
        self.parts = {Spoof(): 1, 'ok': 2}
        self.items = [Plain(), Spoof()]

    def predict(self, x):
        return x


class Recording(type):
    """Every hook a reflective read of the class could run is recorded, including reads of dunder attributes."""

    def __getattribute__(cls, name):
        HITS.append('getattribute:' + name)
        return type.__getattribute__(cls, name)

    def __getattr__(cls, name):
        HITS.append('getattr:' + name)
        raise AttributeError(name)

    def __instancecheck__(cls, obj):
        HITS.append('instancecheck')
        return False

    def __subclasscheck__(cls, sub):
        HITS.append('subclasscheck')
        return False

    def __eq__(cls, other):
        HITS.append('eq')
        return cls is other

    def __ne__(cls, other):
        HITS.append('ne')
        return cls is not other

    def __hash__(cls):
        HITS.append('hash')
        return 7

    def __repr__(cls):
        HITS.append('repr')
        return 'Odd'


class Odd(metaclass=Recording):
    pass


class SelfHooked:
    """A class whose own instances run code on attribute reads (no metaclass)."""

    def __getattribute__(self, name):
        HITS.append('instance-getattribute:' + name)
        return object.__getattribute__(self, name)


TRAP = Odd()


SELF = SelfHooked()


class Holder:
    """A constructor setting holds TRAP; nothing else is unusual."""

    def __init__(self, value=TRAP, alpha=1.0):
        self.value = value
        self.alpha = alpha

    def fit(self, x):
        return self

    def predict(self, x):
        return x


class Nested:
    """TRAP inside lists, tuples, dicts, a library wrapper, as a class, and under a name outside the signature."""

    def __init__(self, items=None, pair=None, table=None, deep=None, wrapped=None, kind=Odd, own=SELF, alpha=1.0):
        self.items = [TRAP] if items is None else items
        self.pair = (1, TRAP) if pair is None else pair
        self.table = {'a': TRAP} if table is None else table
        self.deep = {'k': [{'j': TRAP}]} if deep is None else deep
        self.wrapped = functools.partial(print, TRAP) if wrapped is None else wrapped
        self.kind = kind
        self.own = own
        self.alpha = alpha
        self.stray = TRAP                     # stored, not a constructor setting

    def fit(self, x):
        return self

    def predict(self, x):
        return x


class PlainHelper:
    pass


class Ordinary:
    """An ordinary model: its settings must still be shown exactly as before."""

    def __init__(self, alpha=1.0, name='m', steps=(1, 2), opts=None, helper=None):
        self.alpha = alpha
        self.name = name
        self.steps = steps
        self.opts = {'depth': 3} if opts is None else opts
        self.helper = PlainHelper() if helper is None else helper

    def fit(self, x):
        return self

    def predict(self, x):
        return x
