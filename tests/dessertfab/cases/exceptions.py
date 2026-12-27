"""Calls around try / except / else / finally, match guards and generators: which calls happen on every path."""


def prepare(x):
    return x


def scale(x):
    return x


def fallback(x):
    return x


def guard(x):
    return bool(x)


def cleanup(x):
    return x


def finish(x):
    return x


class Flow:
    def caught(self, x, fn):
        try:
            z = fn(x)
            return scale(z)                  # skipped when fn raises: the handler returns normally
        except Exception:
            return fallback(x)

    def caught_then_continue(self, x):
        try:
            z = prepare(x)
            z = scale(z)                     # skipped when prepare raises
        except ValueError:
            z = x
        return finish(z)                     # reached on every path

    def reraised(self, x):
        try:
            z = prepare(x)
            z = scale(z)
        except ValueError:
            raise
        return finish(z)

    def with_else(self, x):
        try:
            z = prepare(x)
        except ValueError:
            return fallback(x)
        else:
            z = scale(z)                     # only when prepare did not raise
        return finish(z)

    def with_finally(self, x):
        try:
            z = prepare(x)
        finally:
            cleanup(x)                       # always
        return finish(z)

    def matched(self, x):
        match x:
            case 1 if guard(x):
                return scale(x)
            case _:
                return fallback(x)

    def deferred(self, x):
        g = (scale(i) for i in x)           # the body runs only if g is consumed
        return x if g else x
