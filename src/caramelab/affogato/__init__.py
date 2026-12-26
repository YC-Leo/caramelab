"""Affogato: factorised magnitude-shape forecasting for non-negative hourly series (1 to 7 days ahead)."""
from .. import __version__  # one version for the whole caramelab package

from .config import AffogatoConfig, PRESETS
from .model import Affogato, ForecastBundle, NotFittedError
from .batch import forecast_many
from .validation import InputError

__all__ = ['Affogato', 'AffogatoConfig', 'PRESETS', 'forecast_many', 'InputError', 'NotFittedError', 'ForecastBundle', '__version__']
