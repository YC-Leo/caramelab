"""CarameLens: statistical evidence about a dataset before any model is trained.

Use ``from caramelab import lens`` and ``lens.audit(frame, ...)``. No predictive model is fitted; every finding
is a descriptive statistic or an explicitly assumption-gated test, linked to the table it came from.
"""

try:
    import scipy as _scipy  # noqa: F401
    import matplotlib as _matplotlib  # noqa: F401
except ImportError as exc:  # pragma: no cover - exercised by the installed-wheel smoke test
    raise ImportError(
        f"CarameLens needs the optional 'lens' dependencies ({exc.name} is missing): pip install 'caramelab[lens]'"
    ) from exc

from .core import audit
from .adapters import capabilities
from .config import Budget, Split, Calibration, Ambiguity, Representation, Sensitivity, Stability, EntityScope
from .report import Report, Evidence

from ._version import __version__ as __version__, SCHEMA_VERSION as SCHEMA_VERSION

__all__ = [
    "audit",
    "capabilities",
    "Budget",
    "Split",
    "Calibration",
    "Ambiguity",
    "Representation",
    "Sensitivity",
    "Stability",
    "EntityScope",
    "Report",
    "Evidence",
]
