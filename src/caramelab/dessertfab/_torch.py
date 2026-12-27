"""PyTorch knowledge for dessertfab: roles of torch.nn and torch.optim parts, the parts of a module, and its settings.

Nothing here imports torch: it is used only when torch objects are already in the program.
"""
from __future__ import annotations

import sys

_CONTAINERS = ('Sequential', 'ModuleList', 'ModuleDict', 'ParameterList', 'ParameterDict')
_LAYER_FILES = ('linear', 'conv', 'rnn', 'transformer')
_FUNCTIONAL = [
    (('relu', 'gelu', 'sigmoid', 'tanh', 'softmax', 'log_softmax', 'silu', 'leaky_relu', 'elu', 'selu', 'mish',
      'softplus', 'hardtanh', 'glu'), 'activation'),
    (('dropout', 'dropout1d', 'dropout2d', 'dropout3d', 'alpha_dropout'), 'regularize'),
    (('mse_loss', 'l1_loss', 'cross_entropy', 'nll_loss', 'binary_cross_entropy', 'binary_cross_entropy_with_logits',
      'huber_loss', 'smooth_l1_loss', 'kl_div', 'cosine_embedding_loss', 'triplet_margin_loss'), 'loss'),
    (('layer_norm', 'batch_norm', 'group_norm', 'instance_norm', 'normalize'), 'scale'),
    (('max_pool1d', 'max_pool2d', 'max_pool3d', 'avg_pool1d', 'avg_pool2d', 'avg_pool3d', 'adaptive_avg_pool1d',
      'adaptive_avg_pool2d', 'adaptive_max_pool1d', 'adaptive_max_pool2d'), 'reduce'),
    (('linear', 'bilinear', 'conv1d', 'conv2d', 'conv3d', 'scaled_dot_product_attention'), 'layer'),
    (('embedding', 'one_hot'), 'encode'),
]


def _nn():
    torch = sys.modules.get('torch')
    return getattr(torch, 'nn', None) if torch is not None else None


def is_module(o) -> bool:
    nn = _nn()
    return nn is not None and issubclass(type(o), nn.Module)      # type(): isinstance could run the object's code


def is_library_module(o) -> bool:
    from . import _safe
    return is_module(o) and _safe.module(type(o)).startswith('torch.')


def role(name: str, module: str):
    """(role, family) of a torch class or function, or None."""
    if module.startswith('torch.optim'):
        return 'optimizer', None
    if module.startswith('torch.utils.data'):
        return 'input', None
    if module.startswith('torch.nn.functional'):
        for names, r in _FUNCTIONAL:
            if name in names:
                return r, 'neural'
        return None
    if not module.startswith('torch.nn.modules'):
        return None
    part = module.rsplit('.', 1)[-1]
    if part == 'loss' or name.endswith('Loss'):
        return 'loss', None
    if part == 'container':
        return ('pipeline' if name == 'Sequential' else 'union'), 'neural'
    if name == 'MultiheadAttention' or part in _LAYER_FILES and name not in ('Identity',):
        return 'layer', 'neural'
    if part == 'activation':
        return 'activation', 'neural'
    if part == 'dropout':
        return 'regularize', 'neural'
    if 'Norm' in name or part in ('batchnorm', 'normalization', 'instancenorm'):
        return 'scale', 'neural'
    if part in ('pooling', 'pixelshuffle'):
        return 'reduce', 'neural'
    if part == 'sparse':
        return 'encode', 'neural'
    if part in ('flatten', 'padding', 'upsampling', 'fold', 'channelshuffle') or name == 'Identity':
        return 'feature', 'neural'
    return 'layer', 'neural'


def children(o):
    """(list of (name, child), arrangement) of a module. Library layers are single machines; module lists and dicts
    are see-through, so their items take names like ``layers[0]``."""
    if is_library_module(o) and type(o).__name__ not in _CONTAINERS:
        return [], 'single'
    out = []
    for name, child in o.named_children():
        if type(child).__name__ in ('ModuleList', 'ModuleDict') and type(child).__module__.startswith('torch.'):
            items = child.items() if type(child).__name__ == 'ModuleDict' else enumerate(child)
            out += [(f'{name}[{k!r}]' if isinstance(k, str) else f'{name}[{k}]', c) for k, c in items]
        else:
            out.append((name, child))
    return out, ('sequence' if type(o).__name__ == 'Sequential' else 'parallel')


def is_optimizer(o) -> bool:
    return type(o).__module__.startswith('torch.optim') and hasattr(o, 'param_groups')


def raw_params(o):
    """Settings for torch objects where the constructor-signature rule does not work, else None."""
    if is_optimizer(o) and isinstance(getattr(o, 'defaults', None), dict):
        return {k: v for k, v in o.defaults.items() if k != 'params' and not callable(v)}
    return None


def extra_params(o) -> dict:
    if is_module(o):
        try:
            return {'n_parameters': int(sum(p.numel() for p in o.parameters()))}
        except Exception:
            return {}
    return {}


def updates(opt, model) -> bool:
    """True when this optimizer changes this module's weights."""
    try:
        ids = {id(p) for g in opt.param_groups for p in g['params']}
        return any(id(p) in ids for p in model.parameters())
    except Exception:
        return False


def mode(o):
    """'train' when a module's forward can change its weights (training mode, gradients on), else 'infer'."""
    if not is_module(o):
        return None
    torch = sys.modules['torch']
    return 'train' if o.training and torch.is_grad_enabled() else 'infer'
