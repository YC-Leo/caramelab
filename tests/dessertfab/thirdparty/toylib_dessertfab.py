"""The adapter a toylib maintainer would ship in their own package."""
from caramelab.dessertfab import adapters


class ToyAdapter(adapters.Adapter):
    name = 'toylib'
    capabilities = frozenset({'label', 'structure', 'settings'})

    def matches(self, obj):
        return type(obj).__module__.endswith('toylib')

    def label(self, obj):
        if type(obj).__name__ == 'ToyBoost':
            return {'role': 'model', 'family': 'ensemble', 'dessert': {'name': 'Toy oven'}}
        return {'role': 'model', 'family': 'linear'}

    def children(self, obj):
        stages = obj.__dict__.get('stages')
        if stages is None:
            return None
        return [(f'stage{i}', s) for i, s in enumerate(stages)], 'sequence'

    def settings(self, obj):
        stages = obj.__dict__.get('stages')
        return {'fitted_stages': len(stages)} if stages is not None else None
