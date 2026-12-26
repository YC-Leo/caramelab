"""Crepe: multiresolution continuation retrieval for non-negative hourly series (1 to 7 days ahead)."""
from .. import __version__  # one version for the whole caramelab package

from .config import CrepeConfig, PRESETS
from .model import ForecastBundle, Crepe, NotFittedError
from .scenarios import weighted_scenario_bounds
from .batch import forecast_many
from .validation import InputError

__all__ = ['Crepe', 'CrepeConfig', 'PRESETS', 'forecast_many', 'InputError', 'NotFittedError', 'ForecastBundle',
           'weighted_scenario_bounds', '__version__']
