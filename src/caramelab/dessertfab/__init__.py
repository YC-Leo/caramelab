"""dessertfab: see the architecture of a model or ML pipeline as a dessert factory, and compare two versions of it.

Nothing is run to draw it:

- :func:`blueprint` reads a model or pipeline (fitted or not) without training or predicting. For your own classes and
  functions it also reads their source: which methods and helpers each method calls, with real docstrings, source
  locations and stages (training, inference, transform, evaluation). Links read from the source say how sure they
  are, and what cannot be read is listed, never guessed.
- :class:`Graph` describes a pipeline by hand, for code that cannot be read automatically.
- :func:`compare` takes two saved blueprints (or graphs) and lists what was added, removed, re-implemented,
  reconfigured, re-documented, rewired or moved to another stage, and what cannot be compared.

Models stored elsewhere work too: pass an MLflow URI, a cloud folder or a pickle file to :func:`blueprint` with
``trusted=True`` (loading a stored model runs code stored with it), and save a factory into an MLflow run with
:func:`log_factory`.

Every component gets a role (what it is for), a confidence and the rule that decided it. Label your own code with
:func:`station` when the automatic recognition can't know what it is for.

Recording a real run is experimental and kept apart: see :mod:`caramelab.dessertfab.experimental`.
"""
from ._graph import Belt, Event, Factory, Group, Station
from ._contract import CONTRACT, ContractError, load, validate
from ._declare import Graph, Node, Out
from . import adapters, experimental
from ._compare import Comparison, compare
from ._inspect import blueprint
from ._roles import FAMILIES, ROLES, register_adapter, station
from ._sources import load_artifact, log_factory

__all__ = ['blueprint', 'compare', 'Comparison', 'station', 'register_adapter', 'log_factory', 'load_artifact',
           'Factory', 'Station', 'Belt', 'Group', 'Event', 'ROLES', 'FAMILIES', 'load', 'validate', 'ContractError',
           'CONTRACT', 'Graph', 'Node', 'Out', 'adapters', 'experimental']
