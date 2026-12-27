"""Nested models: a parent with a child with a leaf, a child that cannot be read passively, and a lone part."""

from . import HITS


class Leaf:
    def predict(self, x):
        return x


class Child:
    def __init__(self):
        self.leaf = Leaf()

    def predict(self, x):
        return self.leaf.predict(x)


class Hidden:
    """A class whose attribute access is the user's code: it is drawn opaque."""

    def __init__(self):
        self.leaf = Leaf()

    def __getattr__(self, name):
        HITS.append('hidden getattr')
        raise AttributeError(name)

    def predict(self, x):
        return x


class Parent:
    def __init__(self, child=None):
        self.child = Child() if child is None else child

    def predict(self, x):
        return self.child.predict(x)


class Lone:
    def predict(self, x):
        return x
