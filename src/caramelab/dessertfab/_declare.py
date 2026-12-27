"""Describe a pipeline by hand: no model is run and no ML library is needed.

Example::

    from caramelab import dessertfab as fab

    g = fab.Graph('churn model')
    raw = g.input('customers', schema=['age', 'plan', 'spend'])
    clean = g.step('clean', role='impute', inputs=raw)
    feats = g.step('features', role='encode', inputs=clean)
    labels = g.input('labels', role='target')
    model = g.step('gbm', role='model', family='tree_ensemble', inputs=[feats, labels], settings={'n_estimators': 300})
    g.output('scores', inputs=model)
    g.to_html('churn.html')
"""
from __future__ import annotations

import json
import re

from ._contract import CONTRACT, ContractError, check, to_factory, validate
from ._params import _hide, safe
from ._roles import ROLES

_NAME = re.compile(r'[^A-Za-z0-9_.-]+')


class Node:
    """A component of a :class:`Graph`: what ``input``, ``step``, ``external`` and ``output`` return."""

    __slots__ = ('graph', 'id', 'name')

    def __init__(self, graph, id_, name):
        self.graph, self.id, self.name = graph, id_, name

    def out(self, name: str) -> 'Out':
        """One named output of this node, to pass as an input elsewhere: ``inputs={'scores': model.out('scores')}``."""
        if not isinstance(name, str) or not name:
            raise ValueError('an output needs a non-empty name')
        return Out(self, name)

    def __repr__(self):
        return f'<Node {self.name!r} ({self.id})>'


class Out:
    """A named output of a :class:`Node` (what :meth:`Node.out` returns)."""

    __slots__ = ('node', 'name')

    def __init__(self, node, name):
        self.node, self.name = node, name

    def __repr__(self):
        return f'<Out {self.name!r} of {self.node.name!r}>'


KINDS = ('data', 'control', 'depends')


class Graph:
    """A pipeline described by hand. Build it with :meth:`input`, :meth:`step`, :meth:`external`, :meth:`output`,
    :meth:`connect` and :meth:`subgraph`; draw it with :meth:`to_html`; exchange it as JSON (format 1.0).

    Parameters
    ----------
    name : str
        Shown in the page title.
    """

    def __init__(self, name: str = 'pipeline', *, _root=None, _room=None):
        self.name = name
        self._root = _root or self
        self._room = _room                             # the Node whose room this subgraph is
        if _root is None:
            self._components: list[dict] = []
            self._edges: list[dict] = []
            self._rooms: dict[str, list] = {}           # component id -> member ids, in order
            self._loops: dict[str, dict] = {}
            self._warnings: list[str] = []
            self._ports: dict[tuple, dict] = {}         # (component, direction, name) -> port record

    # ---------------------------------------------------------------- building
    def _add(self, name, kind, role, family=None, settings=None, dessert=None, description=None) -> Node:
        root = self._root
        if not isinstance(name, str) or not name:
            raise ValueError('every node needs a non-empty name')
        base = (f'{self._room.id}/' if self._room is not None else '') + (_NAME.sub('_', name) or 'node')
        if any(c['id'] == base for c in root._components):
            raise ValueError(f'a node called {name!r} already exists here; names must be unique within a graph')
        if role not in ROLES:
            root._warnings.append(f'{name}: unknown role {role!r}, drawn as unknown')
            role = 'unknown'
        c = dict(id=base, name=name, qualname=name, kind=kind, role=role, family=family,
                 confidence=1.0, recognized_by='user', settings={k: safe(_hide(k, v)) for k, v in (settings or {}).items()},
                 changed=[], defaults_unknown=[], origin='declared', dessert=dessert, minor=False, ran=True,
                 raised=0, unresolved=[], source=None)
        if description:
            c['settings']['description'] = safe(description)
        root._components.append(c)
        if self._room is not None:
            root._rooms[self._room.id].append(base)
        return Node(root, base, name)

    def _wire(self, inputs, node: Node):
        for port, src in _ports(inputs):
            self.connect(src, node, port=port)

    def input(self, name: str, *, role: str = 'input', schema=None, shape=None, dtype=None,
              description: str | None = None) -> Node:
        """Data coming into the pipeline (a table, a stream, labels). ``schema``: column names; ``shape``, ``dtype``:
        what it looks like. Use ``role='target'`` for labels: drawn as a loading dock all the same."""
        settings = {k: v for k, v in (('schema', list(schema) if schema else None), ('shape', tuple(shape) if shape
                                       else None), ('dtype', dtype)) if v is not None}
        if role == 'target':
            settings['kind'] = 'target'
            role = 'input'
        return self._add(name, 'input', role, settings=settings, description=description)

    def step(self, name: str, *, role: str = 'unknown', family: str | None = None, inputs=(), settings=None,
             dessert: dict | None = None, description: str | None = None) -> Node:
        """A step that takes data and passes data on: a transformer, a model, a function. ``inputs``: a Node, a list
        of Nodes, or {port name: Node}. ``role`` is one of ``dessertfab.ROLES`` (an unknown role is drawn as unknown,
        with a warning). ``dessert``: ``{'name': ..., 'sprite': ...}`` to override the picture."""
        node = self._add(name, 'object', role, family, settings, dessert, description)
        self._wire(inputs, node)
        return node

    def external(self, name: str, *, inputs=(), role: str = 'unknown', description: str | None = None) -> Node:
        """A component dessertfab cannot look into: a remote service, a feature store, a compiled job."""
        node = self._add(name, 'external', role, dessert={'name': 'Supplier', 'sprite': 'input'},
                         description=description or 'outside the pipeline: not looked into')
        self._wire(inputs, node)
        return node

    def output(self, name: str, *, inputs=(), role: str = 'output', description: str | None = None) -> Node:
        """Results leaving the pipeline."""
        node = self._add(name, 'output', role, description=description)
        self._wire(inputs, node)
        return node

    def _port(self, node: Node, direction: str, name: str) -> str:
        key = (node.id, direction, name)
        ports = self._root._ports
        if key not in ports:
            ports[key] = dict(id=f'{node.id}:{direction}:{name}', component=node.id, name=name, direction=direction)
        return ports[key]['id']

    def connect(self, src, dst: Node, *, label: str | None = None, port: str | None = None,
                loop: bool = False, kind: str = 'data') -> None:
        """A link from `src` to `dst`. ``src`` is a Node or one of its named outputs (``node.out('scores')``);
        ``port`` names the input of `dst` it feeds. ``kind``: ``'data'`` (data flows), ``'control'`` (one step drives
        another, such as an optimizer updating a network) or ``'depends'`` (must run first; nothing is passed).
        ``loop=True`` marks a link that goes back to an earlier step on purpose (an iterative refit, a feedback
        loop); any other cycle is an error when the graph is checked."""
        if kind not in KINDS:
            raise ValueError(f'kind must be one of {KINDS}, got {kind!r}')
        out = None
        if isinstance(src, Out):
            src, out = src.node, src.name
        for n, what in ((src, 'source'), (dst, 'destination')):
            if not isinstance(n, Node):
                raise TypeError(f'the {what} must be a Node returned by this graph, got {type(n).__name__}')
            if n.graph is not self._root:
                raise ValueError(f'{n.name!r} belongs to another graph')
        text = label or ' '.join(x for x in ((out and f'{out}'), (port and f'into {port}')) if x)
        self._root._edges.append(dict(id=f'e{len(self._root._edges)}', kind=kind, src=src.id, dst=dst.id,
                                      source='declared', evidence='declared', evidence_counts={'declared': 1},
                                      label=text, labels=[text] if text else [], count=1,
                                      immediate=kind == 'data' or None,
                                      src_port=self._port(src, 'out', out) if out else None,
                                      dst_port=self._port(dst, 'in', port) if port else None,
                                      artifact=None, loop=bool(loop)))

    def subgraph(self, name: str, *, role: str = 'pipeline', inputs=(), settings=None,
                 loop: dict | None = None) -> 'Graph':
        """A room holding steps of its own (a preprocessing stage, a cross-validation loop). Nodes added to the
        returned graph are drawn inside it. ``loop``: ``{'kind': 'cv_folds', 'count': 5}`` to show a repetition."""
        node = self._add(name, 'object', role, settings=settings)
        self._wire(inputs, node)
        self._root._rooms[node.id] = []
        if loop:
            self._root._loops[node.id] = dict(loop)
        sub = Graph(name, _root=self._root, _room=node)
        sub.node = node
        return sub

    # ---------------------------------------------------------------- checking and output
    @property
    def warnings(self) -> list[str]:
        """Things accepted but worth knowing (an unknown role drawn as unknown)."""
        return list(self._root._warnings)

    def to_contract(self) -> dict:
        """The format 1.0 document; raises :class:`ContractError` listing every problem."""
        root = self._root
        doc = dict(format=CONTRACT, meta=dict(mode='declared', title=root.name, warnings=list(root._warnings)),
                   components=[dict(c) for c in root._components], invocations=[], artifacts=[],
                   ports=[dict(p) for p in root._ports.values()],
                   edges=[dict(e) for e in root._edges],
                   containers=[dict(id=f'room:{cid}', component=cid, members=list(m), loop=root._loops.get(cid))
                               for cid, m in root._rooms.items() if m],
                   events=[], coverage={}, views={})
        return check(doc)

    def validate(self) -> list[str]:
        """Every problem (empty when the graph is fine)."""
        try:
            return validate(self.to_contract())
        except ContractError as e:
            return e.problems

    def to_factory(self):
        return to_factory(self.to_contract())

    def to_html(self, path=None, **kwargs) -> str:
        """The page (written to ``path`` when given); keyword arguments as for ``Factory.to_html``."""
        kwargs.setdefault('title', f'dessertfab · {self._root.name}')
        return self.to_factory().to_html(path, **kwargs)

    def _repr_html_(self) -> str:
        """Shown inline in Jupyter and IPython: the page in a sandboxed frame."""
        from ._render import frame
        return frame(self.to_html(), title='dessertfab graph')

    def to_json(self, path=None, indent=1) -> str:
        text = json.dumps(self.to_contract(), indent=indent)
        if path is not None:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
        return text

    def __repr__(self):
        root = self._root
        return f'<Graph {root.name!r}: {len(root._components)} nodes, {len(root._edges)} links>'


def _ports(inputs):
    """[(port name or None, Node)] from a Node, a list of Nodes or {port: Node}."""
    if inputs is None:
        return []
    if isinstance(inputs, (Node, Out)):
        return [(None, inputs)]
    if isinstance(inputs, dict):
        return [(str(k), v) for k, v in inputs.items()]
    if isinstance(inputs, (list, tuple)):
        return [(None, v) for v in inputs]
    raise TypeError(f'inputs must be a Node (or node.out(name)), a list of them or a dict of them, '
                    f'got {type(inputs).__name__}')
