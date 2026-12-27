"""Small algorithms read from source: branches, early returns, loops, state kept between methods, two entry
points that share a step, inheritance, and a standalone function."""
from sklearn.linear_model import Ridge

FACTOR = 2


def a(x):
    """Add one."""
    return x + 1


def b(x):
    return x - 1


def c(x):
    return x * 2


def scale(x):
    """Multiply by the module constant FACTOR."""
    return x * FACTOR


class Flow:
    """Example flow with branches, early returns, state and calls the reader cannot follow."""

    def predict(self, x, flag=True):
        if flag:
            return a(x)
        return b(x)

    def dead(self, x):
        return a(x)
        b(x)                                   # unreachable on purpose

    def branches(self, x, flag):
        z = a(x)
        if flag:
            z = b(x)
        return c(z)

    def both(self, x, flag):
        if flag:
            z = a(x)
        else:
            z = b(x)
        return c(z)

    def unknown(self, x, callback):
        z = a(x)
        return c(callback(z))

    def guarded(self, x):
        if x is None:
            raise ValueError('no data')
        return a(x)

    def looped(self, x, n):
        z = x
        for _ in range(n):
            z = a(z)
        return c(z)

    def fit(self, x):
        """Learn the state."""
        self.state = a(x)
        self.coef_ = b(x)
        return self

    def transform(self, x):
        """Use the learned state."""
        return c(self.state) + self.coef_

    def global_obj(self, x):
        return GLOBAL.predict(x)

    def closure(self, x):
        def inside(y):
            return a(y)
        return inside(x)


GLOBAL = Ridge()


def model_fn(x):
    """Standalone custom model: prepare, then double."""
    return c(a(x))


def shared_prep(x):
    """Shared by training and inference."""
    return a(x)


def _fit_only(x):
    return b(x)


class Staged:
    """Two entry points and helpers: training, inference and a shared preparation step."""

    def fit(self, x):
        z = shared_prep(x)
        self.w_ = _fit_only(z)
        return self

    def predict(self, x):
        return c(shared_prep(x)) * self.w_

    def _post(self, x):
        return x


class Base:
    def fit(self, x):
        """Inherited fit."""
        return a(x)


class Child(Base):
    def predict(self, x):
        return b(x)


class Parent:
    def __init__(self, models):
        self.models = models


class Combiner:
    """A helper object of the user's own class that is not a model part (no fit, predict or transform)."""

    def combine(self, x):
        return a(x)


class UsesCombiner:
    """Calls a method of a stored helper object."""

    def __init__(self):
        self.combiner = Combiner()
        self.coef_ = [1.0]

    def predict(self, x):
        return self.combiner.combine(x) + self.coef_.count(1.0)
