"""Context managers and first calls: a manager counts as passing errors through only when it is proven to be a
known library object, and a call is certain only when nothing evaluated before it can fail."""
import warnings
from warnings import catch_warnings

import numpy as np
from numpy import errstate as np_errstate


def prepare(x):
    return x + 1


def finish(x):
    return x / 2


class Swallow:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return True


def errstate():
    """Named like numpy's errstate, but swallows errors."""
    return Swallow()


class Flow:
    def named_like_numpy(self, x):
        with errstate():                          # local definition: not numpy's
            prepare(x)
            finish(x)
        return 0

    def shadowed_module(self, x, np):            # noqa: ARG002 (np is a parameter here)
        with np.errstate(invalid='ignore'):
            prepare(x)
            finish(x)
        return 0

    def proven_numpy(self, x):
        with np.errstate(invalid='ignore'):
            prepare(x)
            finish(x)
        with np_errstate(divide='ignore'):
            prepare(x)
            finish(x)
        return 0

    def proven_warnings(self, x):
        with warnings.catch_warnings():
            prepare(x)
            finish(x)
        with catch_warnings():
            prepare(x)
            finish(x)
        return 0

    def receiver_first(self, x):
        try:
            return self.missing(finish(x))        # self.missing is looked up before finish runs
        except Exception:
            return 0

    def local_receiver_first(self, x, obj):
        try:
            return obj.method(finish(x))
        except Exception:
            return 0

    def unbound_name_first(self, x):
        try:
            return not_defined_anywhere(prepare(x))   # noqa: F821 (looking up the name can fail first)
        except NameError:
            return 0

    def bound_name_first(self, x):
        try:
            z = finish(prepare(x))                # finish is a module function: prepare runs first
        except ValueError:
            z = 0
        return z

    def local_argument(self, x):
        y = x
        try:
            z = prepare(y)                        # y is a local name: not proven bound in general
            z = finish(z)
        except ValueError:
            z = 0
        return z

    def conditional_argument(self, x, flag):
        if flag:
            y = x
        try:
            z = prepare(y)                        # y is unbound when flag is false
            z = finish(z)
        except (ValueError, UnboundLocalError):
            z = 0
        return z
