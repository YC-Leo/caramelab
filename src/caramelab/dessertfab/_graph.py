"""The Factory: stations, belts, groups and events (the in-memory model behind a page; older saved format dessertfab/0.2)."""
from __future__ import annotations

import json
import math
import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

FORMAT = 'dessertfab/0.5'          # 0.2: Station.defaults_unknown, raised, Belt.evidence; 0.3: Belt.evidence_counts,
                                   # Belt.labels, Station.unresolved; 0.4: 'declared' evidence (structure, by hand);
                                   # 0.5: everything a 1.0 contract holds (ids, ports, artifacts, per-call invocations,
                                   # edge kinds, ports and loops on belts, direct handoffs, unknown fields)
MAX_LABELS = 6
EVIDENCE = ('observed', 'declared', 'inferred', 'potential')   # strongest first; 'declared': said, not seen run


@dataclass
class Station:
    id: str
    name: str
    qualname: str
    kind: str                       # 'object', 'function', 'method' or 'input'
    role: str = 'unknown'
    family: str | None = None
    confidence: float = 0.0
    recognized_by: str = 'unknown'
    params: dict = field(default_factory=dict)
    changed: list = field(default_factory=list)
    defaults_unknown: list = field(default_factory=list)   # settings whose default could not be read without side effects
    parent: str | None = None
    calls: dict = field(default_factory=dict)
    dessert: dict | None = None
    minor: bool = False             # a helper folded into its caller below detail level 3 (review mode)
    ran: bool | None = True         # False: built but never called in a recorded run; None: not known (blueprints)
    raised: int = 0                 # calls that ended by raising an exception
    unresolved: list = field(default_factory=list)   # inputs made inside the recording by code that could not be seen
    origin: str | None = None       # contract: 'declared', 'discovered' or 'observed' (None: from the factory's mode)
    source: str | None = None       # contract: file and line, when known
    extra: dict = field(default_factory=dict)        # contract fields dessertfab does not use, kept as they came


@dataclass
class Belt:
    src: str
    dst: str
    label: str = ''
    count: int = 1
    found_by: str = 'structure'
    evidence: str = 'observed'      # the strongest kind seen: 'observed', 'declared', 'inferred' or 'potential'
    evidence_counts: dict = field(default_factory=dict)   # how many times each kind was seen
    labels: list = field(default_factory=list)             # distinct labels seen (first MAX_LABELS)
    id: str | None = None           # contract edge id (None: numbered when exported)
    kind: str = 'data'              # 'data', 'control' (no data: an optimizer stepping a network) or 'depends' (order)
    immediate: bool | None = None   # True: every occurrence a direct handoff; False: all found through ancestry
    handoffs: dict = field(default_factory=dict)          # occurrences by 'direct', 'ancestry', 'unknown'
    src_port: str | None = None     # the port pair and artifact, when every occurrence had the same one
    dst_port: str | None = None
    artifact: str | None = None
    port_pairs: list = field(default_factory=list)        # distinct (src_port, dst_port) seen (first MAX_LABELS)
    artifacts: list = field(default_factory=list)         # distinct artifacts carried (first MAX_LABELS)
    loop: bool = False              # goes back to an earlier step on purpose (declared feedback)
    extra: dict = field(default_factory=dict)


@dataclass
class Group:
    id: str
    station: str
    members: list = field(default_factory=list)
    loop: dict | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Event:
    t: float
    type: str
    station: str
    method: str = ''
    info: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)       # fields of a loaded event dessertfab does not use, kept as they came
    present: list | None = None                     # which known fields a loaded event had (None: all of them)


def _strict(x):
    if isinstance(x, float) and not math.isfinite(x):
        return 'nan' if math.isnan(x) else ('inf' if x > 0 else '-inf')
    if isinstance(x, dict):
        return {k: _strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_strict(v) for v in x]
    return x


class Factory:
    """A discovered pipeline: stations (components), belts (data between them), groups (containers) and events."""

    def __init__(self, mode: str):
        self.stations: list[Station] = []
        self.belts: list[Belt] = []
        self.groups: list[Group] = []
        self.events: list[Event] = []
        self.invocations: list[dict] = []     # one per call (record) or as a document gave them; see to_contract
        self.ports: list[dict] = []
        self.artifacts: list[dict] = []
        self.extras: dict = {}                # top-level fields of a contract document dessertfab does not use
        self.meta = dict(mode=mode, created=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                         python=platform.python_version(), libraries={})
        self._belt_index = {}
        self._by_id = None

    # ---------------------------------------------------------------- building
    def add_station(self, **kw) -> Station:
        s = Station(id=f's{len(self.stations)}', **kw)
        self.stations.append(s)
        return s

    def add_group(self, station: Station, loop=None) -> Group:
        g = Group(id=f'g{len(self.groups)}', station=station.id, loop=loop)
        self.groups.append(g)
        return g

    def add_belt(self, src: str, dst: str, label: str = '', found_by: str = 'structure',
                 evidence: str | None = None, *, immediate: bool | None = None, src_port: str | None = None,
                 dst_port: str | None = None, artifact: str | None = None) -> Belt:
        """Add one occurrence of data (or control) going from `src` to `dst`; occurrences with the same ends and
        found the same way share a belt. `immediate`: True when `src` handed this very value over, False when it is
        an ancestor found through code that could not be watched, None when not known."""
        if evidence is None:                      # structure is what a model says it does, not something seen run
            evidence = 'declared' if found_by in ('structure', 'declared') else 'observed'
        key = (src, dst, found_by)
        b = self._belt_index.get(key)
        if b is None:
            b = Belt(src=src, dst=dst, label=label, found_by=found_by, evidence=evidence, count=0,
                     kind='control' if found_by == 'control' else 'data')
            self._belt_index[key] = b
            self.belts.append(b)
        elif EVIDENCE.index(evidence) < EVIDENCE.index(b.evidence):   # seen with more certainty this time
            b.evidence, b.label = evidence, label
        b.count += 1
        b.evidence_counts[evidence] = b.evidence_counts.get(evidence, 0) + 1
        if label and label not in b.labels and len(b.labels) < MAX_LABELS:
            b.labels.append(label)
        how = 'direct' if immediate is True else 'ancestry' if immediate is False else 'unknown'
        b.handoffs[how] = b.handoffs.get(how, 0) + 1
        b.immediate = True if set(b.handoffs) == {'direct'} else False if set(b.handoffs) == {'ancestry'} else None
        if src_port is not None or dst_port is not None:
            pair = [src_port, dst_port]
            if pair not in b.port_pairs and len(b.port_pairs) < MAX_LABELS:
                b.port_pairs.append(pair)
            b.src_port, b.dst_port = b.port_pairs[0] if len(b.port_pairs) == 1 else (None, None)
        if artifact is not None:
            if artifact not in b.artifacts and len(b.artifacts) < MAX_LABELS:
                b.artifacts.append(artifact)
            b.artifact = b.artifacts[0] if len(b.artifacts) == 1 else None
        return b

    # ---------------------------------------------------------------- reading
    def station_by_id(self, sid: str) -> Station:
        """The station with this id (``'s3'``, or the id a loaded document gave it)."""
        if self._by_id is None or len(self._by_id) != len(self.stations):
            self._by_id = {s.id: s for s in self.stations}
        try:
            return self._by_id[sid]
        except KeyError:
            raise KeyError(f'no station with id {sid!r}') from None

    def station(self, name: str) -> Station:
        """The first station with this name (step name, function name or class name)."""
        for s in self.stations:
            if s.name == name:
                return s
        raise KeyError(name)

    def find(self, name: str) -> list[Station]:
        """All stations with this name, or else those whose class or function is called this."""
        hits = [s for s in self.stations if s.name == name]
        return hits or [s for s in self.stations if s.qualname.rsplit('.', 1)[-1] == name]

    def to_dict(self) -> dict:
        """Plain data, valid as strict JSON: non-finite numbers become the strings 'nan', 'inf' and '-inf'."""
        return _strict(dict(format=FORMAT, meta=self.meta, stations=[asdict(s) for s in self.stations],
                            belts=[asdict(b) for b in self.belts], groups=[asdict(g) for g in self.groups],
                            events=[asdict(e) for e in self.events], invocations=self.invocations,
                            ports=self.ports, artifacts=self.artifacts, extras=self.extras))

    def to_html(self, path=None, **kwargs) -> str:
        """The factory as a self-contained, animated HTML page (written to ``path`` when given).

        Keyword arguments: ``title``, ``theme`` ('pastel', 'night', 'bold'), ``labels`` ('dessert', 'both',
        'code') and ``detail`` (1 overview, 2 settings, 3 full). All of them can also be changed on the page.
        """
        from ._render import to_html
        return to_html(self, path, **kwargs)

    def show(self, **kwargs) -> str:
        """Open the page in the default browser; returns the temporary file it was written to."""
        from ._render import show
        return show(self, **kwargs)

    def _repr_html_(self) -> str:
        from ._render import repr_html
        return repr_html(self)

    def to_contract(self) -> dict:
        """The factory as a format 1.0 contract document (plain data; see docs/dessertfab/contract.md)."""
        from ._contract import from_factory
        return from_factory(self)

    @classmethod
    def from_contract(cls, doc: dict) -> 'Factory':
        """A Factory from a format 1.0 document (validated first)."""
        from ._contract import to_factory
        return to_factory(doc)

    def to_json(self, path=None, indent=1, contract: bool = True) -> str:
        """JSON text of the factory in the contract format 1.0 (validated by :func:`validate`, read by :func:`load`
        and :func:`compare`); written to `path` too when given. ``contract=False`` writes the older internal format
        0.4 instead (still read by :func:`load`)."""
        data = _strict(self.to_contract()) if contract else self.to_dict()
        text = json.dumps(data, indent=indent, default=str, allow_nan=False)
        if path is not None:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
        return text

    def summary(self) -> str:
        """Plain-text view: every station with its role, how it was recognised, and its changed settings."""
        by_id = {s.id: s for s in self.stations}
        lines = []

        def show(s, depth):
            conf = f'{s.confidence:.2f}'
            role = s.role + (f'/{s.family}' if s.family else '')
            extra = ''
            if s.changed:
                extra = '  changed: ' + ', '.join(f'{k}={s.params.get(k)!r}' for k in s.changed[:4])
            calls = ''
            if s.calls:
                calls = '  calls: ' + ', '.join(f'{m}×{c["count"]}' for m, c in s.calls.items())
            lines.append(f'{"  " * depth}{s.name:<22} {role:<22} {conf} {s.recognized_by:<16}{calls}{extra}')
            for g in self.groups:
                if g.station == s.id:
                    loop = f'  [loop: {g.loop["kind"]} × {g.loop["count"]}]' if g.loop else ''
                    if loop:
                        lines.append(f'{"  " * (depth + 1)}{loop.strip()}')
                    for m in g.members:
                        show(by_id[m], depth + 1)

        grouped = {m for g in self.groups for m in g.members}
        for s in self.stations:
            if s.id not in grouped:
                show(s, 0)
        if self.belts:
            lines.append('belts:')
            for b in self.belts:
                lines.append(f'  {by_id[b.src].name} -> {by_id[b.dst].name}  [{b.label}] ×{b.count} ({b.found_by})')
        return '\n'.join(lines)

    def __repr__(self):
        return f'<Factory {self.meta["mode"]}: {len(self.stations)} stations, {len(self.belts)} belts, {len(self.groups)} groups>'
