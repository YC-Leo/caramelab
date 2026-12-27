"""Role recognition: what a component is for, how sure we are, and which rule decided.

Rules, first match wins: user label (1.0), adapter (0.95), known library (0.9), behaviour (0.6), name (0.4), unknown.
"""
from __future__ import annotations

import re

from . import _adapters, _safe
from ._params import has_method

ROLES = ('input', 'split', 'impute', 'scale', 'encode', 'feature', 'select', 'reduce', 'route', 'pipeline', 'union',
         'model', 'layer', 'activation', 'regularize', 'combine', 'calibrate', 'search', 'loss', 'optimizer', 'metric',
         'postprocess', 'output', 'unknown')
FAMILIES = ('linear', 'tree', 'tree_ensemble', 'ensemble', 'neighbors', 'svm', 'kernel', 'naive_bayes', 'neural',
            'cluster', 'forecaster', 'other')
UNSURE = 0.5          # the most a guess can claim without being shown as recognised
CONFIDENCE = {'user': 1.0, 'adapter': 0.95, 'library': 0.9, 'behaviour+name': 0.7, 'behaviour': 0.6, 'name': 0.4, 'unknown': 0.0}
_REFINES = {'feature': ('scale', 'impute', 'encode', 'select', 'reduce', 'feature'), 'model': ('combine', 'calibrate', 'route')}

MODEL_METHODS = ('predict', 'predict_proba', 'decision_function', 'forward')
TRANSFORM_METHODS = ('transform', 'fit_transform')



# ------------------------------------------------------------------ user labels and adapters
def station(role: str | None = None, *, family: str | None = None, name: str | None = None,
            dessert: dict | None = None, id: str | None = None, stage: str | None = None, block: str | None = None):
    """Declare what your own class, function or object is, for dessertfab. Every argument is optional.

    Parameters
    ----------
    role, family, name, dessert : optional
        What it is for, when the automatic recognition cannot know.
    id : str, optional
        A stable identity of your choosing. :func:`compare` matches components by it, so a part keeps its identity
        when it moves to another attribute or position. Without one, components are matched by their automatic key.
    stage : str, optional
        The stage it belongs to (``training``, ``inference``, ``transform``, ``evaluation`` or a word of your own),
        instead of the stage read from method names.
    block : str, optional
        The algorithm block it belongs to in the overview, instead of the automatic grouping.

    Example::

        @dessertfab.station(role='combine', block='Blending')
        class MyBlender: ...

        dessertfab.station(id='short-term')(model)      # on one object

    It stores a ``__dessertfab__`` dictionary on its target and returns the target; nothing else changes.
    """
    if role is not None and role not in ROLES:
        raise ValueError(f'unknown role {role!r}; choose from {ROLES}')
    for k, v in (('id', id), ('stage', stage), ('block', block)):
        if v is not None and (type(v) is not str or not v.strip()):
            raise ValueError(f'{k} must be a non-empty string')
    lab = {k: v for k, v in dict(role=role, family=family, name=name, dessert=dessert, id=id, stage=stage,
                                 block=block).items() if v is not None}

    def mark(target):
        target.__dessertfab__ = dict(lab)
        return target
    return mark


def register_adapter(predicate, label: dict, name: str):
    """Register a label-only adapter: ``predicate(obj)`` -> True means ``label`` applies (role, family, name, dessert).
    For adapters that also give structure, settings or data, subclass ``dessertfab.adapters.Adapter``."""
    if label.get('role') not in ROLES:
        raise ValueError(f'unknown role {label.get("role")!r}')
    _adapters.register(_adapters.LabelAdapter(name, predicate, label))


# ------------------------------------------------------------------ known libraries
_SK_SUB = {
    'impute': ('impute', None), 'feature_selection': ('select', None), 'feature_extraction': ('encode', None),
    'decomposition': ('reduce', None), 'manifold': ('reduce', None), 'random_projection': ('reduce', None),
    'cross_decomposition': ('reduce', None), 'linear_model': ('model', 'linear'), 'tree': ('model', 'tree'),
    'neighbors': ('model', 'neighbors'), 'svm': ('model', 'svm'), 'naive_bayes': ('model', 'naive_bayes'),
    'neural_network': ('model', 'neural'), 'gaussian_process': ('model', 'kernel'), 'kernel_ridge': ('model', 'kernel'),
    'cluster': ('model', 'cluster'), 'mixture': ('model', 'cluster'), 'calibration': ('calibrate', None),
    'metrics': ('metric', None), 'dummy': ('model', 'other'), 'isotonic': ('model', 'other'),
    'multiclass': ('model', 'ensemble'), 'multioutput': ('model', 'ensemble'), 'discriminant_analysis': ('model', 'linear'),
    'semi_supervised': ('model', 'other'), 'covariance': ('model', 'other'),
}


def _sklearn(name: str, module: str):
    parts = module.split('.')
    if parts[0] != 'sklearn' or len(parts) < 2:
        return None
    sub = parts[1].lstrip('_')
    if sub == 'pipeline':
        return {'Pipeline': ('pipeline', None), 'FeatureUnion': ('union', None)}.get(name, ('unknown', None))
    if sub == 'compose':
        return {'ColumnTransformer': ('route', None), 'TransformedTargetRegressor': ('model', 'other')}.get(name, ('unknown', None))
    if sub == 'preprocessing':
        if re.search(r'Scaler|Normalizer|QuantileTransformer|PowerTransformer', name):
            return ('scale', None)
        if re.search(r'Encoder|Binarizer|KBinsDiscretizer', name):
            return ('encode', None)
        return ('feature', None)
    if sub == 'ensemble':
        if name.startswith(('Stacking', 'Voting')):
            return ('combine', None)
        if name.startswith(('RandomForest', 'ExtraTrees', 'GradientBoosting', 'HistGradientBoosting', 'IsolationForest',
                            'RandomTreesEmbedding')):
            return ('model', 'tree_ensemble')
        return ('model', 'ensemble')
    if sub == 'model_selection':
        if name.endswith('SearchCV'):
            return ('search', None)
        if name in ('train_test_split',) or name.endswith(('Fold', 'Split', 'ShuffleSplit')) or 'Out' in name:
            return ('split', None)
        if name.startswith(('cross_val', 'cross_validate', 'learning_curve', 'validation_curve')):
            return ('metric', None)
        return None
    return _SK_SUB.get(sub)


from ._torch import role as _torch_role  # noqa: E402

_LIBRARIES = {'sklearn': _sklearn, 'torch': lambda name, module: _torch_role(name, module) or ('unknown', None),
              'xgboost': lambda name, module: ('model', 'tree_ensemble') if name == 'train' else None}


def _library(name: str, module: str):
    root = (module or '').split('.')[0]
    fn = _LIBRARIES.get(root)
    if fn is None:
        return None
    hit = fn(name, module)
    if hit is None or hit[0] == 'unknown':
        return None
    return hit, f'library:{root}'


# ------------------------------------------------------------------ behaviour and names
def _behaviour(obj, n_model_children: int):
    has = lambda m: has_method(obj, m)  # noqa: E731
    if has('step') and has('zero_grad'):
        return ('optimizer', None)
    if has('forward'):
        return ('model', 'neural')
    if has('fit') and any(has(m) for m in ('predict', 'predict_proba', 'decision_function')):
        if n_model_children >= 2:
            return ('combine', None)
        return ('model', None)
    if has('transform'):
        return ('feature', None)
    if has('predict'):
        return ('model', None)
    return None


_NAME_RULES = [
    (r'imput|fill_?na|fill_?missing|missing', ('impute', None)),
    (r'scal(e|er|ing)|normali[sz]|standardi[sz]', ('scale', None)),
    (r'encod|one_?hot|vectori[sz]|tokeni[sz]|bucket|discreti[sz]|(^|_)bin(s|ning|ner)?($|_)', ('encode', None)),
    (r'(^|_)select|feature_?filter', ('select', None)),
    (r'(^|_)pca|reduc|embed', ('reduce', None)),
    (r'score|metric|accuracy|rmse|mae|mse|auc|evaluat|error', ('metric', None)),
    (r'split|fold|holdout|hold_out|partition', ('split', None)),
    (r'(^|_)(load|read|fetch)', ('input', None)),
    (r'loss|criterion|objective', ('loss', None)),
    (r'optimi[sz]|(^|_)(sgd|adam)', ('optimizer', None)),
    (r'stack|blend|ensemble|averag|vote|voting|combin', ('combine', None)),
    (r'calibrat|(^|_)correct(or|ion|ed)?($|_)|adjust', ('calibrate', None)),
    (r'switch|router|dispatch|(^|_)gate($|_|d)', ('route', None)),
    (r'clip|round|post_?process', ('postprocess', None)),
    (r'feature|engineer|transform|clean|prep', ('feature', None)),
    (r'(^|_)(fit|train)|model|predict|regress|classif|forecast', ('model', None)),
]


def _subclass_of(cls, module_prefix: str, name: str) -> bool:
    return any(_safe.name(c) == name and _safe.module(c).startswith(module_prefix) for c in _safe.mro(cls)[1:])


def _words(name: str) -> str:
    s = re.sub(r'(?<=[a-z0-9])(?=[A-Z])', '_', name)          # CamelCase -> camel_case
    return s.lower()


def _by_name(name: str):
    w = _words(name)
    for pattern, hit in _NAME_RULES:
        if re.search(pattern, w):
            return hit
    return None


# ------------------------------------------------------------------ entry point
def recognize(target, *, is_function: bool = False, n_model_children: int = 0, overrides: dict | None = None) -> dict:
    """Role of an object instance or a function: dict(role, family, confidence, recognized_by, name, dessert)."""
    cls = target if is_function else type(target)
    if _safe.is_class(cls):
        name, module = _safe.name(cls), _safe.module(cls)
    else:                                                            # a function (or other callable) given directly
        name = getattr(cls, '__name__', None) or _safe.name(type(target))
        module = getattr(cls, '__module__', '') or ''
        name, module = (name if type(name) is str else '?'), (module if type(module) is str else '')
    out = dict(role='unknown', family=None, confidence=0.0, recognized_by='unknown', name=None, dessert=None)

    def done(hit, rule, extra=None):
        role, family = hit
        out.update(role=role, family=family, recognized_by=rule, confidence=CONFIDENCE[rule.split(':')[0]])
        if extra:
            out.update({k: v for k, v in extra.items() if k in ('name', 'dessert') and v is not None})
        return out

    keys = (target, name, f'{module}.{name}') if is_function else (cls, name, f'{module}.{name}')
    for key in keys:                                                 # 1. user mapping / decorator
        if overrides and key in overrides and type(overrides[key]) is dict and overrides[key].get('role'):
            lab = overrides[key]
            return done((lab['role'], lab.get('family')), 'user', lab)
    lab = declared(target, is_function)
    if lab.get('role'):
        return done((lab['role'], lab.get('family')), 'user', lab)
    if not is_function:                                              # 2. your adapters
        a, lab = _adapters.label(target, user_only=True)
        if lab is not None and lab.get('role') in ROLES:
            return done((lab['role'], lab.get('family')), f'adapter:{a.name}', lab)
        a, lab = _adapters.label(target, builtin_only=True)          # 3. known libraries (built-in adapters)
        if lab is not None and lab.get('role') in ROLES:
            return done((lab['role'], lab.get('family')), lab.get('rule') or f'library:{a.name}', lab)
    else:
        lib = _library(name, module)                                 # 3. functions of known libraries
        if lib is not None:
            return done(lib[0], lib[1])
    if not is_function and _subclass_of(cls, 'mlflow.pyfunc', 'PythonModel'):   # a custom MLflow model
        return done(('pipeline', None), 'library:mlflow')
    if not is_function and _subclass_of(cls, 'torch.nn.modules.module', 'Module'):   # your own network
        return done(('model', 'neural'), 'library:torch')
    if not is_function:                                              # 4. behaviour
        hit = _behaviour(target, n_model_children)
        if hit is not None:
            named = _by_name(name)                                   # a name can make a behaviour more specific
            if named is not None and named[0] == 'combine' and n_model_children < 2:
                named = None                                         # nothing to combine: the name alone is not enough
            if named is not None and named[0] in _REFINES.get(hit[0], ()) and named[0] != hit[0]:
                return done(named, 'behaviour+name')
            done(hit, 'behaviour')
            if hit[0] == 'model' and n_model_children == 1:          # wraps one model: could be a corrector, a
                out['confidence'] = UNSURE                           # calibrator, a wrapper... say it is a guess
            return out
    hit = _by_name(name)                                             # 5. name
    if hit is not None:
        return done(hit, 'name')
    return out                                                       # 6. unknown


def declared(target, is_function: bool = False) -> dict:
    """What the code declares about itself with :func:`station` (role, id, stage, block...): on a function, on the
    object itself, or on its class. Read from the stored dictionaries only; {} when nothing is declared."""
    if is_function:
        d = _safe.instance_dict(target) if _safe.is_function(target) else None
        lab = (d or {}).get('__dessertfab__')
    else:
        lab = (_safe.instance_dict(target) or {}).get('__dessertfab__')
        if type(lab) is not dict:
            lab = _safe.lookup(type(target), '__dessertfab__')
    return dict(lab) if type(lab) is dict else {}


def is_model_like(obj) -> bool:
    """Has the methods of something that learns and predicts or transforms (an estimator, a layer, a model)."""
    t = type(obj)
    if _safe.is_class(obj) or obj is None or issubclass(t, (str, bytes, int, float)) or \
            _safe.lookup(t, 'shape') is not None:
        return False
    return any(has_method(obj, m) for m in ('fit', 'predict', 'transform', 'forward', 'fit_transform'))
