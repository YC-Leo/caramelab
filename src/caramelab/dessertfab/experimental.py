"""Experimental features, not part of the supported release: they may change or go away.

:func:`record` traces a real training or inference run. It watches the run with a profiler, so it is slower than
the run itself, and it is not yet trustworthy enough to be supported: some provenance (aliases, values handed through
wrappers, identity returns) can be wrong, and it is not guaranteed to leave every model untouched. Use
:func:`caramelab.dessertfab.blueprint` and :func:`caramelab.dessertfab.compare` for supported, static views.

Nothing in the supported API imports or enables the recorder; it is loaded only when :func:`record` is called.
"""
from __future__ import annotations

import warnings


class ExperimentalWarning(UserWarning):
    """Warns that an experimental dessertfab feature is being used."""


def record(labels: dict | None = None, max_events: int = 20000, hide_internals: bool = True,
           user_packages=(), review: bool = False, safe_to_build=(), max_invocations: int = 5000):
    """Record a training or inference run (experimental). Arguments as for the recorder described in
    the dessertfab guide; returns a context manager whose ``.factory`` holds the result::

        from caramelab.dessertfab.experimental import record
        with record() as rec:
            model.fit(X, y)
        rec.factory.to_html('run.html')
    """
    warnings.warn('dessertfab.experimental.record is experimental: the picture of a recorded run can be wrong, and '
                  'recording is not guaranteed to leave the model untouched. Prefer dessertfab.blueprint.',
                  ExperimentalWarning, stacklevel=2)
    from ._trace import record as _record
    return _record(labels, max_events, hide_internals, user_packages, review, safe_to_build, max_invocations)
