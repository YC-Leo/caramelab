"""caramelab: an open lab for new machine-learning algorithms for prediction.

Each model is its own submodule with its own API; import the one you need, for example
``from caramelab import affogato``. Importing ``caramelab`` alone loads no model.
"""
__version__ = '0.1.0'

MODELS = ('affogato', 'crepe')

__all__ = ['MODELS', '__version__']
