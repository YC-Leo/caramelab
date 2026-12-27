"""Calls that can be skipped on a path that goes on normally: an earlier expression raising, a returning finally,
a context manager that may swallow errors, chained comparisons."""
import warnings

import numpy as np


def prepare(x):
    """Prepare a feature."""
    return x + 1


def optimize(x):
    """One optimisation step."""
    return x * 2


def finish(x):
    """Final post-processing."""
    return x / 2


class Skips:
    def attribute_first(self, x):
        try:
            return x.attr + finish(x)        # x.attr may raise before finish runs; the handler returns
        except AttributeError:
            return 0

    def nested_first(self, x):
        try:
            z = finish(prepare(x))           # prepare may raise before finish runs
        except ValueError:
            z = 0
        return z

    def finally_returns(self, x):
        try:
            prepare(x)
            finish(x)                        # skipped when prepare raises; finally's return swallows the error
        finally:
            return 0                         # noqa: B012

    def unknown_manager(self, x, manager):
        with manager:
            prepare(x)
            finish(x)                        # skipped when prepare raises and the manager suppresses it
        return optimize(x)                   # reached either way

    def known_manager(self, x):
        with warnings.catch_warnings():      # never suppresses
            prepare(x)
            finish(x)
        with np.errstate(invalid='ignore'):
            optimize(x)
        return x

    def chained(self, x):
        return x < prepare(x) < finish(x)    # finish only when the first comparison holds

    def simple_first(self, x):
        try:
            z = prepare(x)                   # attempted on every path
            z = finish(z)
        except ValueError:
            z = 0
        return z
