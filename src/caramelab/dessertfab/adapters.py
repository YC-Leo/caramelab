"""Adapters: teach dessertfab a library (see the dessertfab guide, "Teaching dessertfab a library").

Example::

    from caramelab.dessertfab import adapters

    class ToyAdapter(adapters.Adapter):
        name = 'toy'
        capabilities = frozenset({'label', 'structure'})

        def matches(self, obj):
            return type(obj).__module__.startswith('toylib')

        def label(self, obj):
            return {'role': 'model', 'family': 'ensemble'}

        def children(self, obj):
            return [(f'stage{i}', s) for i, s in enumerate(obj.stages)], 'sequence'

    adapters.register(ToyAdapter())
"""
from ._adapters import CAPABILITIES, GROUP, Adapter, discover, errors, register, registered, unregister

__all__ = ['Adapter', 'register', 'unregister', 'registered', 'discover', 'errors', 'GROUP', 'CAPABILITIES']
