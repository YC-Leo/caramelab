"""The dessertfab contract, format 1.0 (docs/dessertfab/contract.md).

One JSON document that every source writes (a hand-drawn :class:`Graph`, :func:`blueprint`, :func:`record`, adapters,
imported runs) and the page reads. Plain dicts and lists only, so it can be written by other tools and languages.

Records
-------
components   things that exist: steps, models, functions, methods, inputs, outputs, outside services
invocations  calls of a component's method (``count`` identical calls may share one record)
artifacts    versions of data: description, shape, dtype, schema; never the values
ports        named inputs and outputs of a component (``X``, ``return``, ``self.state``)
edges        typed links: ``data``, ``control`` (no data), ``depends`` (order only); each with ``source`` (how it was
             learned) and ``evidence`` (how certain it is)
containers   where components sit: a component's room and its members in order, with an optional loop
events       the timeline of a recorded run
coverage     what was and was not seen (trace), adapters used and their errors
views        hints for the page that change no facts

Converting to and from the Factory (format 0.4) loses nothing: ``Factory.from_contract(f.to_contract())`` gives back
the same Factory.
"""
from __future__ import annotations

import collections
import copy
import json
import os
import pathlib

from . import _safe

CONTRACT = 'dessertfab-contract/1.0'
MODES = ('structure', 'trace', 'hybrid', 'declared', 'import')
KINDS = ('object', 'function', 'method', 'input', 'output', 'external')
EDGE_KINDS = ('data', 'control', 'depends', 'call', 'state')
SOURCES = ('trace', 'return', 'structure', 'control', 'declared', 'adapter', 'annotation', 'source')
STAGES = ('training', 'inference', 'transform', 'evaluation', 'custom')
EVIDENCE = ('observed', 'declared', 'inferred', 'potential', 'unknown')
ORIGINS = ('declared', 'discovered', 'observed')

_COMPONENT_KEYS = ('id', 'name', 'qualname', 'kind', 'role', 'family', 'confidence', 'recognized_by', 'settings',
                   'changed', 'defaults_unknown', 'origin', 'dessert', 'minor', 'ran', 'raised', 'unresolved', 'source',
                   'key', 'stages', 'doc', 'code', 'fitted', 'opaque', 'library_calls', 'identity', 'inventory',
                   'state', 'block')
INVENTORY = ('complete', 'limited', 'not read', 'opaque', 'adapter', 'library')
_REF = {'type': 'object', 'properties': {'port': {'type': ['string', 'null']}, 'artifact': {'type': ['string', 'null']},
                                         'in_place': {'type': 'boolean'}}}

_STR, _STRS = {'type': 'string'}, {'type': 'array', 'items': {'type': 'string'}}
_NSTR = {'type': ['string', 'null']}
# Every field of ``meta`` that dessertfab writes or reads has a shape; other fields are extensions, kept as they are.
_META = {
    'mode': {'enum': list(MODES)}, 'python': _STR, 'created': _STR, 'title': _STR, 'factory_format': _STR,
    'libraries': {'type': 'object', 'additionalProperties': _STR},
    'architecture': {'type': 'object', 'properties': {
        'stages': _STRS,
        'blocks': {'type': 'array', 'items': {'type': 'object', 'properties': {
            'id': _STR, 'name': _STR, 'by': _STR, 'stages': _STRS, 'entries': _STRS, 'members': _STRS}}}}},
    'adapters': {'type': 'object', 'properties': {'used': _STRS, 'errors': {'type': 'array', 'items': {'type': 'object'}}}},
    'coverage': {'type': 'object'}, 'sampling': {'type': 'object'}, 'review': {'type': 'boolean'},
    'warnings': _STRS,
    'diff': {'type': 'object', 'additionalProperties': _STR},
    'diff_rows': {'type': 'array', 'items': {'type': 'object', 'required': ['key', 'change', 'detail'],
                                             'properties': {'key': _STR, 'change': _STR, 'detail': _STR}}},
    'diff_removed': {'type': 'array', 'items': {'type': 'object', 'required': ['key', 'name', 'kind'],
                                                'properties': {'key': _STR, 'name': _STR, 'kind': _STR,
                                                               'parent': _NSTR}}},
    'diff_limits': _STRS,
}

SCHEMA = {
    '$schema': 'https://json-schema.org/draft/2020-12/schema',
    '$id': 'https://raw.githubusercontent.com/YC-Leo/caramelab/main/docs/dessertfab/contract-1.0.schema.json',
    'title': 'dessertfab contract 1.0',
    'type': 'object',
    'required': ['format', 'meta', 'components', 'edges'],
    'properties': {
        'format': {'const': CONTRACT},
        'meta': {'type': 'object', 'required': ['mode'], 'properties': _META},
        'components': {'type': 'array', 'items': {
            'type': 'object', 'required': ['id', 'name', 'kind'],
            'properties': {
                'id': {'type': 'string', 'minLength': 1}, 'name': {'type': 'string'},
                'qualname': {'type': 'string'}, 'kind': {'enum': list(KINDS)}, 'role': {'type': 'string'},
                'family': {'type': ['string', 'null']}, 'confidence': {'type': 'number', 'minimum': 0, 'maximum': 1},
                'recognized_by': {'type': 'string'}, 'settings': {'type': 'object'},
                'changed': {'type': 'array', 'items': {'type': 'string'}},
                'defaults_unknown': {'type': 'array', 'items': {'type': 'string'}},
                'origin': {'enum': list(ORIGINS)}, 'dessert': {'type': ['object', 'null']},
                'minor': {'type': 'boolean'}, 'ran': {'type': ['boolean', 'null']}, 'raised': {'type': 'integer', 'minimum': 0},
                'unresolved': {'type': 'array', 'items': {'type': 'string'}},
                'source': {'type': ['string', 'null']},
                'key': {'type': 'string', 'minLength': 1},
                'stages': {'type': 'array', 'items': {'type': 'string', 'minLength': 1}},
                'doc': {'type': ['object', 'null'], 'required': ['summary'],
                        'properties': {'summary': {'type': 'string'}, 'text': {'type': 'string'},
                                       'inherited': {'type': 'boolean'}}},
                'code': {'type': ['object', 'null'],
                         'properties': {'path': {'type': ['string', 'null']},
                                        'start': {'type': 'integer', 'minimum': 1},
                                        'end': {'type': 'integer', 'minimum': 1},
                                        'fingerprint': {'type': 'string'},
                                        'constants': {'type': 'object'},
                                        'external': {'type': 'array', 'items': {'type': 'string'}},
                                        'redacted': {'type': 'array', 'items': {'type': 'string'}},
                                        'defined_in': {'type': 'string'}, 'decorated': {'type': 'boolean'}}},
                'fitted': {'enum': [True, False, None, 'partial']}, 'opaque': {'type': 'boolean'},
                'library_calls': {'type': 'array', 'items': {'type': 'string'}},
                'identity': {'type': ['string', 'null'], 'minLength': 1},
                'inventory': {'enum': list(INVENTORY)},
                'state': {'type': 'object', 'required': ['writes', 'reads'],
                          'properties': {'writes': {'type': 'array', 'items': {'type': 'string'}},
                                         'reads': {'type': 'array', 'items': {'type': 'string'}}}},
                'block': {'type': 'string'}}}},
        'invocations': {'type': 'array', 'items': {
            'type': 'object', 'required': ['id', 'component', 'method'],
            'properties': {'id': {'type': 'string'}, 'component': {'type': 'string'}, 'method': {'type': 'string'},
                           'count': {'type': 'integer', 'minimum': 0},
                           'seconds': {'type': 'number', 'minimum': 0},
                           'inputs': {'type': 'array', 'items': _REF}, 'outputs': {'type': 'array', 'items': _REF},
                           'aggregate': {'type': 'boolean'}}}},
        'artifacts': {'type': 'array', 'items': {'type': 'object', 'required': ['id'],
                                                 'properties': {'id': {'type': 'string'},
                                                                'component': {'type': ['string', 'null']},
                                                                'port': {'type': ['string', 'null']}}}},
        'ports': {'type': 'array', 'items': {
            'type': 'object', 'required': ['id', 'component', 'name', 'direction'],
            'properties': {'id': {'type': 'string'}, 'component': {'type': 'string'}, 'name': {'type': 'string'},
                           'direction': {'enum': ['in', 'out']}, 'artifact': {'type': ['string', 'null']}}}},
        'edges': {'type': 'array', 'items': {
            'type': 'object', 'required': ['id', 'kind', 'src', 'dst', 'source', 'evidence'],
            'properties': {
                'id': {'type': 'string'}, 'kind': {'enum': list(EDGE_KINDS)}, 'src': {'type': 'string'},
                'dst': {'type': 'string'}, 'source': {'type': 'string'}, 'evidence': {'enum': list(EVIDENCE)},
                'evidence_counts': {'type': 'object', 'propertyNames': {'enum': list(EVIDENCE)},
                                    'additionalProperties': {'type': 'integer', 'minimum': 0}},
                'label': {'type': 'string'},
                'labels': {'type': 'array', 'items': {'type': 'string'}}, 'count': {'type': 'integer', 'minimum': 0},
                'immediate': {'type': ['boolean', 'null']}, 'src_port': {'type': ['string', 'null']},
                'dst_port': {'type': ['string', 'null']}, 'artifact': {'type': ['string', 'null']},
                'loop': {'type': 'boolean'},
                'port_pairs': {'type': 'array', 'items': {'type': 'array', 'items': {'type': ['string', 'null']}}},
                'artifacts': {'type': 'array', 'items': {'type': 'string'}},
                'handoffs': {'type': 'object', 'propertyNames': {'enum': ['direct', 'ancestry', 'unknown']},
                             'additionalProperties': {'type': 'integer', 'minimum': 0}}}}},
        'containers': {'type': 'array', 'items': {
            'type': 'object', 'required': ['id', 'component', 'members'],
            'properties': {'id': {'type': 'string'}, 'component': {'type': 'string'},
                           'members': {'type': 'array', 'items': {'type': 'string'}},
                           'loop': {'type': ['object', 'null']}}}},
        'events': {'type': 'array', 'items': {
            'type': 'object', 'required': ['t', 'type', 'component'],
            'properties': {'t': {'type': 'number', 'minimum': 0}, 'type': {'type': 'string'},
                           'component': {'type': 'string'}, 'method': {'type': ['string', 'null']},
                           'info': {'type': 'object'}}}},
        'coverage': {'type': 'object'},
        'views': {'type': 'object'},
    },
}


class ContractError(ValueError):
    """A contract document that does not validate; ``problems`` lists every problem found."""

    def __init__(self, problems):
        self.problems = list(problems)
        super().__init__('; '.join(self.problems[:5]) + (f' (and {len(self.problems) - 5} more)'
                                                         if len(self.problems) > 5 else ''))


_TYPES = {'string': str, 'object': dict, 'array': list, 'boolean': bool, 'null': type(None)}
OBSERVING_SOURCES = ('trace', 'return', 'control')            # sources that saw the run: may claim 'observed'
READING_SOURCES = ('source',)                                 # read from source code: 'inferred' or 'potential' at most
DECLARING_SOURCES = ('declared', 'structure', 'adapter', 'annotation')


def _is(v, t) -> bool:
    if t == 'integer':
        return isinstance(v, int) and not isinstance(v, bool)
    if t == 'number':
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return isinstance(v, _TYPES[t])


def _schema_problems(v, sch, path, out):
    """The subset of JSON Schema used by SCHEMA: type, enum, const, minimum, maximum, minLength, required,
    properties, items, propertyNames, additionalProperties. Never raises on odd input."""
    if len(out) > 200:
        return
    t = sch.get('type')
    if t is not None and not any(_is(v, x) for x in ([t] if isinstance(t, str) else t)):
        out.append(f'{path}: expected {t if isinstance(t, str) else " or ".join(t)}, got {type(v).__name__}')
        return
    if 'const' in sch and v != sch['const']:
        out.append(f'{path}: must be {sch["const"]!r}')
    if 'enum' in sch and (not isinstance(v, (str, int, float, bool, type(None))) or v not in sch['enum']):
        out.append(f'{path}: {v!r} is not one of {tuple(sch["enum"])}')
    if 'minimum' in sch and _is(v, 'number') and v < sch['minimum']:
        out.append(f'{path}: {v} is below the minimum {sch["minimum"]}')
    if 'maximum' in sch and _is(v, 'number') and v > sch['maximum']:
        out.append(f'{path}: {v} is above the maximum {sch["maximum"]}')
    if 'minLength' in sch and isinstance(v, str) and len(v) < sch['minLength']:
        out.append(f'{path}: must not be empty')
    if isinstance(v, dict):
        missing = [k for k in sch.get('required', ()) if k not in v]
        if missing:
            out.append(f'{path}: missing {", ".join(missing)}')
        props = sch.get('properties', {})
        for k, x in v.items():
            if not isinstance(k, str):
                out.append(f'{path}: key {k!r} is not a string')
                continue
            if 'propertyNames' in sch:
                _schema_problems(k, sch['propertyNames'], f'{path} key', out)
            if k in props:
                _schema_problems(x, props[k], f'{path}.{k}', out)
            elif isinstance(sch.get('additionalProperties'), dict):
                _schema_problems(x, sch['additionalProperties'], f'{path}.{k}', out)
    if isinstance(v, list) and 'items' in sch:
        for i, x in enumerate(v):
            _schema_problems(x, sch['items'], f'{path}[{i}]', out)


def validate(doc: dict) -> list[str]:
    """Every problem in a contract document (empty when it is valid); never raises.

    See :func:`_validate` for the rules. Every known shape is checked before it is used; anything unforeseen is
    reported as one problem rather than raised."""
    try:
        plain(doc)
    except ContractError as e:
        return list(e.problems)
    try:
        return _validate(doc)
    except Exception as e:
        return [f'the document could not be checked: {type(e).__name__}: {e}'[:300]]


def _validate(doc: dict) -> list[str]:
    """Every problem in a contract document (empty when it is valid).

    Checks every field against :data:`SCHEMA` (types, enums, bounds), then the rules the schema cannot express: unique
    ids; every reference (components, ports, artifacts, events, members) points to something that exists; a port used
    by an edge belongs to that edge's end and faces the right way; ``evidence_counts`` add up to ``count`` and the
    edge's ``evidence`` is the strongest kind among them; only sources that watched the run (``trace``, ``return``,
    ``control``) may claim ``observed``, a ``declared`` edge claims ``declared``, and an edge read from source code
    claims ``inferred`` or ``potential`` at most; ``immediate`` agrees with ``handoffs``; an invocation's inputs and
    outputs, an artifact's owner and port, and an edge's ``port_pairs`` and ``artifacts`` point to records that exist
    and belong to the right component; a document in ``declared`` mode
    holds declared edges only, and one in ``structure`` mode claims nothing observed; rooms do not contain themselves;
    a declared data edge that closes a cycle is marked ``"loop": true`` (recorded runs may pass data back and forth)."""
    p: list[str] = []
    if not isinstance(doc, dict):
        return ['the document is not an object']
    if doc.get('format') != CONTRACT:
        p.append(f'format must be {CONTRACT!r}, got {doc.get("format")!r}')
    meta = doc.get('meta') if isinstance(doc.get('meta'), dict) else {}
    if meta.get('mode') not in MODES:
        p.append(f'meta.mode must be one of {MODES}')
    _schema_problems(doc, {**SCHEMA, 'properties': {k: v for k, v in SCHEMA['properties'].items() if k != 'format'}},
                     'document', p)                         # format: reported above, in its usual words
    mode = meta.get('mode')
    ids: dict[str, str] = {}

    def rows(key, required):
        out = []
        for r in doc.get(key) if isinstance(doc.get(key), list) else ():
            if isinstance(r, dict) and all(k in r for k in required) and isinstance(r.get('id'), str) and r['id']:
                if r['id'] in ids:
                    p.append(f'duplicate id {r["id"]!r} ({ids[r["id"]]} and {key})')
                    continue
                ids[r['id']] = key
                out.append(r)
        return out

    def ref(x, known):
        return isinstance(x, str) and x in known

    comps = rows('components', ('id', 'name', 'kind'))
    invs = rows('invocations', ('id', 'component', 'method'))
    arts = rows('artifacts', ('id',))
    ports = rows('ports', ('id', 'component', 'name', 'direction'))
    edges = rows('edges', ('id', 'kind', 'src', 'dst', 'source', 'evidence'))
    conts = rows('containers', ('id', 'component', 'members'))
    cid = {c['id'] for c in comps}
    art_ids = {a['id'] for a in arts}
    for c in comps:
        if not (isinstance(c['kind'], str) and c['kind'] in KINDS):
            p.append(f'component {c["id"]}: kind {c["kind"]!r} is not one of {KINDS}')
    port_of = {r['id']: r for r in ports}

    def port_ok(where, pid, owner, direction):
        if pid is None:
            return
        if not ref(pid, port_of):
            p.append(f'{where}: unknown port {pid!r}')
        elif owner is not None and (port_of[pid].get('component') != owner or port_of[pid].get('direction') != direction):
            p.append(f'{where}: port {pid!r} is not an {direction!r} port of {owner!r}')

    for r in invs:
        if not ref(r['component'], cid):
            p.append(f'invocation {r["id"]}: unknown component {r["component"]!r}')
        for side, direction in (('inputs', 'in'), ('outputs', 'out')):
            for j, x in enumerate(r.get(side) if isinstance(r.get(side), list) else ()):
                if not isinstance(x, dict):
                    continue
                where = f'invocation {r["id"]} {side}[{j}]'
                port_ok(where, x.get('port'), r['component'] if ref(r['component'], cid) else None, direction)
                if x.get('artifact') is not None and not ref(x['artifact'], art_ids):
                    p.append(f'{where}: unknown artifact {x["artifact"]!r}')
    for a in arts:
        owner = a.get('component')
        if owner is not None and not ref(owner, cid):
            p.append(f'artifact {a["id"]}: unknown component {owner!r}')
        port_ok(f'artifact {a["id"]}', a.get('port'), owner if ref(owner, cid) else None, 'out')
    for r in ports:
        if not ref(r['component'], cid):
            p.append(f'port {r["id"]}: unknown component {r["component"]!r}')
        if r.get('artifact') is not None and not ref(r['artifact'], art_ids):
            p.append(f'port {r["id"]}: unknown artifact {r["artifact"]!r}')
    rank = {k: i for i, k in enumerate(EVIDENCE)}
    for e in edges:
        for end in ('src', 'dst'):
            if not ref(e[end], cid):
                p.append(f'edge {e["id"]}: unknown {end} {e[end]!r}')
        for end, side, direction in (('src_port', 'src', 'out'), ('dst_port', 'dst', 'in')):
            port = e.get(end)
            if port is None:
                continue
            if not ref(port, port_of):
                p.append(f'edge {e["id"]}: unknown {end} {port!r}')
            elif port_of[port]['component'] != e[side] or port_of[port]['direction'] != direction:
                p.append(f'edge {e["id"]}: {end} {port!r} is not an {direction!r} port of {e[side]!r}')
        if e.get('artifact') is not None and not ref(e['artifact'], art_ids):
            p.append(f'edge {e["id"]}: unknown artifact {e["artifact"]!r}')
        for j, pair in enumerate(e.get('port_pairs') if isinstance(e.get('port_pairs'), list) else ()):
            if not (isinstance(pair, list) and len(pair) == 2):
                p.append(f'edge {e["id"]}: port_pairs[{j}] must be [src_port, dst_port]')
                continue
            for pid, side, direction in ((pair[0], 'src', 'out'), (pair[1], 'dst', 'in')):
                port_ok(f'edge {e["id"]} port_pairs[{j}]', pid, e[side] if ref(e[side], cid) else None, direction)
        for a in e.get('artifacts') if isinstance(e.get('artifacts'), list) else ():
            if not ref(a, art_ids):
                p.append(f'edge {e["id"]}: unknown artifact {a!r} in artifacts')
        hand = e.get('handoffs')
        if isinstance(hand, dict) and isinstance(e.get('immediate'), bool) and \
                all(isinstance(k, str) and _is(n, 'integer') for k, n in hand.items()):
            kinds = {k for k, n in hand.items() if n > 0}
            expect = True if kinds == {'direct'} else False if kinds == {'ancestry'} else None
            if expect is not None and e['immediate'] is not expect:
                p.append(f'edge {e["id"]}: immediate {e["immediate"]} does not match handoffs {hand}')
        ev, src = e['evidence'], e['source']
        if not (isinstance(ev, str) and ev in EVIDENCE):
            p.append(f'edge {e["id"]}: evidence {ev!r} is not one of {EVIDENCE}')
            ev = None
        if not isinstance(src, str):
            p.append(f'edge {e["id"]}: source must be a string, got {type(src).__name__}')
            src = None
        counts = e.get('evidence_counts')
        if isinstance(counts, dict) and counts and all(k in rank and _is(n, 'integer') and n >= 0
                                                       for k, n in counts.items()):
            if _is(e.get('count'), 'integer') and sum(counts.values()) != e['count']:
                p.append(f'edge {e["id"]}: evidence_counts add up to {sum(counts.values())}, count is {e["count"]}')
            present = [k for k, n in counts.items() if n > 0]
            if ev in rank and present and min(present, key=rank.get) != ev:
                p.append(f'edge {e["id"]}: evidence {ev!r} is not the strongest of its evidence_counts')
        if ev == 'observed' and src not in OBSERVING_SOURCES:
            p.append(f'edge {e["id"]}: evidence "observed" needs a source that watched the run '
                     f'({", ".join(OBSERVING_SOURCES)}), not {src!r}')
        if src == 'declared' and ev not in ('declared', 'unknown', None):
            p.append(f'edge {e["id"]}: a declared edge cannot claim evidence {ev!r}')
        if src in READING_SOURCES and ev in ('observed', 'declared'):
            p.append(f'edge {e["id"]}: an edge read from source code cannot claim {ev!r}')
        if mode == 'declared' and src != 'declared':
            p.append(f'edge {e["id"]}: a declared document holds declared edges only, not source {src!r}')
        if mode == 'structure' and ev == 'observed':
            p.append(f'edge {e["id"]}: a structure document (nothing ran) cannot claim "observed"')
    for i, ev in enumerate(doc.get('events') if isinstance(doc.get('events'), list) else ()):
        if isinstance(ev, dict) and 'component' in ev and not ref(ev['component'], cid):
            p.append(f'events[{i}]: unknown component {ev["component"]!r}')
    parent = {}
    for g in conts:
        if not ref(g['component'], cid):
            p.append(f'container {g["id"]}: unknown component {g["component"]!r}')
        for m in g['members'] if isinstance(g['members'], list) else ():
            if not ref(m, cid):
                p.append(f'container {g["id"]}: unknown member {m!r}')
            elif m in parent:
                p.append(f'component {m!r} is in two containers ({parent[m][0]} and {g["id"]})')
            else:
                parent[m] = (g['id'], g['component'])
    for m in parent:                                          # a room must not hold itself, directly or not
        seen, x = set(), m
        while x in parent:
            if x in seen:
                p.append(f'containers form a cycle through {m!r}')
                break
            seen.add(x)
            x = parent[x][1]
    p += _unmarked_cycles([e for e in edges if ref(e['src'], cid) and ref(e['dst'], cid)], cid)
    return list(dict.fromkeys(p))


def _unmarked_cycles(edges, cid) -> list[str]:
    """Declared data edges that close a cycle without being marked as a loop."""
    nxt: dict[str, list] = {}
    for e in edges:
        if e.get('kind') == 'data' and e.get('source') == 'declared' and e['src'] in cid and e['dst'] in cid and \
                not e.get('loop'):
            nxt.setdefault(e['src'], []).append(e)
    state, bad = {}, []

    def visit(n):
        stack = [(n, iter(nxt.get(n, ())))]
        state[n] = 1
        while stack:
            node, it = stack[-1]
            e = next(it, None)
            if e is None:
                state[node] = 2
                stack.pop()
                continue
            d = e['dst']
            if state.get(d) == 1:
                bad.append(f'edge {e["id"]} ({e["src"]} -> {d}) closes a cycle; mark it "loop": true if intended')
            elif d not in state:
                state[d] = 1
                stack.append((d, iter(nxt.get(d, ()))))
    for n in list(nxt):
        if n not in state:
            visit(n)
    return bad


def check(doc: dict) -> dict:
    """The document itself when it is valid; raises :class:`ContractError` listing every problem otherwise."""
    problems = validate(doc)
    if problems:
        raise ContractError(problems)
    return doc


# ---------------------------------------------------------------- Factory <-> contract
_FOUND_BY = {'trace': ('data', 'trace'), 'return': ('data', 'return'), 'structure': ('data', 'structure'),
             'control': ('control', 'control'), 'adapter': ('data', 'adapter'), 'declared': ('data', 'declared')}
_DOC_KEYS = ('format', 'meta', 'components', 'invocations', 'artifacts', 'ports', 'edges', 'containers', 'events',
             'coverage', 'views')
_BLUEPRINT_FIELDS = ('key', 'stages', 'doc', 'code', 'fitted', 'opaque', 'library_calls', 'identity', 'inventory',
                     'state', 'block')                                       # kept in Station.extra
_COMPONENT_FIELDS = tuple(k for k in _COMPONENT_KEYS if k not in _BLUEPRINT_FIELDS) + ('container', 'parent')
_EDGE_FIELDS = ('id', 'kind', 'src', 'dst', 'source', 'evidence', 'evidence_counts', 'label', 'labels', 'count',
                'immediate', 'src_port', 'dst_port', 'artifact', 'loop', 'port_pairs', 'artifacts', 'handoffs')
_CONTAINER_FIELDS = ('id', 'component', 'members', 'loop')
_ORIGIN_OF = {'trace': 'observed', 'structure': 'discovered', 'blueprint': 'discovered', 'declared': 'declared',
              'import': 'declared', 'hybrid': 'observed'}


def _contract_kind(kind, role):
    return 'output' if kind == 'input' and role == 'output' else kind


def from_factory(F) -> dict:
    """Format 1.0 document of a Factory. Nothing the Factory holds is left out: ids, per-call invocations (calls a
    recording did not keep one by one are summed into one record per method), ports, artifacts, edge kinds, ports and
    artifacts of edges, direct handoffs, loops and every field a loaded document had that dessertfab does not use."""
    d = F.to_dict()
    meta = copy.deepcopy(d['meta'])
    mode = meta.get('mode')
    meta['mode'] = {'blueprint': 'structure'}.get(mode, mode)
    meta['factory_format'] = d['format']
    comps = []
    by_group = {g['id']: g['station'] for g in d['groups']}
    for s in d['stations']:
        c = {k: s[k] for k in ('id', 'name', 'qualname', 'kind', 'role', 'family', 'confidence', 'recognized_by',
                               'changed', 'defaults_unknown', 'dessert', 'minor', 'ran', 'raised', 'unresolved')}
        c['settings'] = s['params']
        c['origin'] = s.get('origin') or _ORIGIN_OF.get(mode, 'observed')
        c['source'] = s.get('source')
        extra = copy.deepcopy(s.get('extra') or {})
        c['kind'] = extra.pop('kind', None) or _contract_kind(c['kind'], s['role'])
        if s.get('parent') is not None:
            c['container'] = s['parent']
            c['parent'] = by_group.get(s['parent'])
        c.update(extra)
        comps.append(c)
    invs = copy.deepcopy(d.get('invocations') or [])
    kept: dict = {}
    for r in invs:
        k = (r.get('component'), r.get('method'))
        n, sec = kept.get(k, (0, 0.0))
        kept[k] = (n + int(r.get('count', 1)), sec + float(r.get('seconds', 0.0)))
    taken = {r.get('id') for r in invs}
    for s in d['stations']:                    # calls a recording counted but did not keep one by one: one record
        for m, call in s['calls'].items():
            n, sec = kept.get((s['id'], m), (0, 0.0))
            rest = int(call.get('count', 0)) - n
            if rest > 0 or (n == 0 and not call.get('count')):
                rid = f'{s["id"]}.{m}'
                while rid in taken:
                    rid += '+'
                taken.add(rid)
                invs.append(dict(id=rid, component=s['id'], method=m, count=max(rest, 0),
                                 seconds=round(max(float(call.get('seconds', 0.0)) - sec, 0.0), 6), aggregate=True))
    edges = []
    for i, b in enumerate(d['belts']):
        kind = b.get('kind') or _FOUND_BY.get(b['found_by'], ('data',))[0]
        e = dict(id=b.get('id') or f'e{i}', kind=kind, src=b['src'], dst=b['dst'], source=b['found_by'],
                 evidence=b['evidence'], evidence_counts=b.get('evidence_counts') or {b['evidence']: b['count']},
                 label=b['label'], labels=b.get('labels') or ([b['label']] if b['label'] else []), count=b['count'],
                 immediate=b.get('immediate'), src_port=b.get('src_port'), dst_port=b.get('dst_port'),
                 artifact=b.get('artifact'), loop=bool(b.get('loop', False)))
        if len(b.get('port_pairs') or ()) > 1:
            e['port_pairs'] = [list(x) for x in b['port_pairs']]
        if len(b.get('artifacts') or ()) > 1:
            e['artifacts'] = list(b['artifacts'])
        if b.get('handoffs'):
            e['handoffs'] = dict(b['handoffs'])
        e.update(copy.deepcopy(b.get('extra') or {}))
        edges.append(e)
    conts = []
    for g in d['groups']:
        c = dict(id=g['id'], component=g['station'], members=list(g['members']), loop=g['loop'])
        c.update(copy.deepcopy(g.get('extra') or {}))
        conts.append(c)
    events = []
    for e in d['events']:
        full = dict(t=e['t'], type=e['type'], component=e['station'], method=e['method'], info=e['info'])
        present = e.get('present')
        ev = {k: v for k, v in full.items() if present is None or k in present}
        ev.update(copy.deepcopy(e.get('extra') or {}))
        events.append(ev)
    doc = dict(format=CONTRACT, meta=meta, components=comps, invocations=invs,
               artifacts=copy.deepcopy(d.get('artifacts') or []), ports=copy.deepcopy(d.get('ports') or []),
               edges=edges, containers=conts, events=events, coverage=meta.pop('coverage', {}),
               views=meta.pop('views', {}))
    for k, v in (d.get('extras') or {}).items():
        doc.setdefault(k, copy.deepcopy(v))
    return doc


def to_factory(doc: dict, *, validate_first: bool = True):
    """The Factory for a 1.0 document (validated first). Lossless: ``to_factory(doc).to_contract()`` keeps every field
    of `doc`. The Factory adds the view the page needs: stations, belts and rooms, with calls summed per method."""
    if validate_first:
        check(doc)
    try:
        return _to_factory(copy.deepcopy(doc))
    except ContractError:
        raise
    except Exception as e:                    # a shape validate() did not foresee is still a problem with the document
        raise ContractError([f'could not load the document: {type(e).__name__}: {e}'[:300]]) from None


def _to_factory(doc: dict):
    from ._graph import Belt, Event, Factory, Group, Station
    meta = doc['meta']
    mode = meta.get('mode', 'import')
    F = Factory(mode={'structure': 'blueprint'}.get(mode, mode))
    F.meta.update(meta)
    F.meta['mode'] = {'structure': 'blueprint'}.get(mode, mode)
    F.meta.pop('factory_format', None)
    if 'created' not in meta:
        F.meta.pop('created', None)
    if doc.get('coverage'):
        F.meta['coverage'] = doc['coverage']
    if doc.get('views'):
        F.meta['views'] = doc['views']
    every_call = list(doc.get('invocations') or [])
    # kept exactly as given (ids, counts, precision); only records this module marked 'aggregate' are rebuilt on export
    F.invocations = [copy.deepcopy(r) for r in every_call if r.get('aggregate') is not True]
    F.ports = list(doc.get('ports') or [])
    F.artifacts = list(doc.get('artifacts') or [])
    F.extras = {k: v for k, v in doc.items() if k not in _DOC_KEYS}
    calls: dict[str, dict] = {}
    for r in every_call:
        c = calls.setdefault(r['component'], {}).setdefault(r['method'], dict(count=0, seconds=0.0))
        c['count'] += int(r.get('count', 1))
        c['seconds'] = round(c['seconds'] + float(r.get('seconds', 0.0)), 6)
    member_of = {m: g['id'] for g in doc.get('containers', []) for m in g['members']}
    default_origin = _ORIGIN_OF.get(mode, 'observed')
    for c in doc['components']:
        kind, role = c['kind'], c.get('role', 'unknown')
        if kind == 'output':
            kind, role = 'input', role if role != 'unknown' else 'output'
        elif kind == 'external':
            kind = 'object'
        extra = {k: v for k, v in c.items() if k not in _COMPONENT_FIELDS}
        if _contract_kind(kind, role) != c['kind']:
            extra['kind'] = c['kind']                     # external: kept, though the page draws it as an object
        st = Station(id=c['id'], name=c['name'], qualname=c.get('qualname', c['name']), kind=kind, role=role,
                     family=c.get('family'), confidence=float(c.get('confidence', 0.0)),
                     recognized_by=c.get('recognized_by', 'unknown'), params=c.get('settings', {}),
                     changed=list(c.get('changed', [])), defaults_unknown=list(c.get('defaults_unknown', [])),
                     parent=member_of.get(c['id']), calls=calls.get(c['id'], {}), dessert=c.get('dessert'),
                     minor=bool(c.get('minor', False)), ran=c['ran'] if 'ran' in c else True, raised=int(c.get('raised', 0)),
                     unresolved=list(c.get('unresolved', [])),
                     origin=None if c.get('origin') == default_origin else c.get('origin'), source=c.get('source'),
                     extra=extra)
        F.stations.append(st)
    for g in doc.get('containers', []):
        F.groups.append(Group(id=g['id'], station=g['component'], members=list(g['members']), loop=g.get('loop'),
                              extra={k: v for k, v in g.items() if k not in _CONTAINER_FIELDS}))
    for i, e in enumerate(doc['edges']):
        b = Belt(src=e['src'], dst=e['dst'], label=e.get('label', ''), count=int(e.get('count', 1)),
                 found_by=e['source'], evidence=e['evidence'] if e['evidence'] != 'unknown' else 'potential',
                 evidence_counts=dict(e.get('evidence_counts') or {e['evidence']: e.get('count', 1)}),
                 labels=list(e.get('labels') or ([e['label']] if e.get('label') else [])),
                 id=None if e['id'] == f'e{i}' else e['id'], handoffs=dict(e.get('handoffs') or {}),
                 kind=e['kind'], immediate=e.get('immediate'), src_port=e.get('src_port'),
                 dst_port=e.get('dst_port'), artifact=e.get('artifact'), loop=bool(e.get('loop', False)),
                 port_pairs=[list(x) for x in e.get('port_pairs') or ()] or
                 ([[e.get('src_port'), e.get('dst_port')]] if e.get('src_port') or e.get('dst_port') else []),
                 artifacts=list(e.get('artifacts') or ()) or ([e['artifact']] if e.get('artifact') else []),
                 extra={k: v for k, v in e.items() if k not in _EDGE_FIELDS})
        if e['evidence'] == 'unknown':
            b.extra['evidence'] = 'unknown'               # drawn as potential, exported as it came
        F.belts.append(b)
        F._belt_index.setdefault((b.src, b.dst, b.found_by), b)
    known = ('t', 'type', 'component', 'method', 'info')
    for e in doc.get('events', []):
        F.events.append(Event(t=e.get('t', 0.0), type=e.get('type', ''), station=e['component'],
                              method=e.get('method') or '', info=e.get('info', {}),
                              extra={k: v for k, v in e.items() if k not in known},
                              present=None if all(k in e for k in known) else [k for k in known if k in e]))
    return F


_PATHS = (pathlib.Path, pathlib.PosixPath, pathlib.WindowsPath, pathlib.PurePath, pathlib.PurePosixPath,
          pathlib.PureWindowsPath)


MAX_DEPTH = 200
_SCALARS = (str, int, float, bool, type(None))


def plain(doc, max_depth: int = MAX_DEPTH):
    """A copy of ``doc`` made only of plain JSON values, or :class:`ContractError` naming the first value that is not.

    Plain means exactly (``type(x) is ...``, never ``isinstance``): ``dict`` or ``collections.OrderedDict`` with ``str``
    keys, ``list`` or ``tuple``, ``str``, ``int``, ``float``, ``bool`` and ``None``. Anything else (another object, a
    subclass of a container or of ``str``, a set, a non-text key), a container that contains itself, or nesting deeper
    than ``max_depth`` is refused. Only the exact built-in containers are iterated, so no code of the document's values
    runs. This keeps the reading of a document inert; it is not a sandbox for running untrusted Python."""
    def where(path):
        return ''.join(f'[{k!r}]' for k in path) or 'the document'

    def walk(x, path, open_):
        t = type(x)
        if _safe.is_one_of(t, _SCALARS):
            return x
        if len(path) >= max_depth:
            raise ContractError([f'{where(path)} is nested more than {max_depth} levels deep'])
        if t is dict or t is collections.OrderedDict or t is list or t is tuple:
            if id(x) in open_:
                raise ContractError([f'{where(path)} contains itself'])
            open_.add(id(x))
            try:
                if t is list or t is tuple:
                    return [walk(v, path + (i,), open_) for i, v in enumerate(list.__iter__(x) if t is list
                                                                              else tuple.__iter__(x))]
                out = {}
                for k, v in dict.items(x):
                    if type(k) is not str:
                        raise ContractError([f'{where(path)} has a key of type {_safe.name(type(k))}; '
                                             f'keys must be text'])
                    out[k] = walk(v, path + (k,), open_)
                return out
            finally:
                open_.discard(id(x))
        raise ContractError([f'{where(path)} is a {_safe.name(t)}, not a JSON value (text, number, true/false, null, '
                             f'list or object)'])

    return walk(doc, (), set())


def read_input(source, who: str = 'load()'):
    """The parsed value of a document given as a dict, JSON text or a path; shared by :func:`load` and ``compare``.

    Types are checked exactly (``type(x) is ...``) before anything is read, so a subclass or another path-like object
    never has its code run: it raises ``TypeError``. A ``pathlib`` path is always a file: a missing one raises
    ``FileNotFoundError``. A string is read as a path when a file of that name exists and it does not look like JSON;
    otherwise it must be JSON text. Text that is not valid JSON raises :class:`ContractError`, except a string that
    looks like a path to a file that does not exist, which raises ``FileNotFoundError``."""
    t = type(source)
    if t is dict or t is collections.OrderedDict:
        return plain(source)
    if _safe.is_one_of(t, _PATHS):
        with open(source, encoding='utf-8') as f:
            return _parse(f.read(), True)
    if t is not str:
        raise TypeError(f'{who} takes a dict, JSON text or a path (str or pathlib), not {_safe.name(t)}')
    stripped = source.strip()
    if stripped and not stripped.startswith(('{', '[')) and os.path.isfile(source):
        with open(source, encoding='utf-8') as f:
            return _parse(f.read(), True)
    return _parse(source, False)


def _parse(text: str, from_file: bool):
    """JSON text parsed; a file whose text is not JSON is a :class:`ContractError` (its contents are not echoed)."""
    try:
        return plain(json.loads(text))
    except RecursionError:
        raise ContractError([f'the document is nested more than {MAX_DEPTH} levels deep']) from None
    except ContractError:
        raise
    except ValueError as e:
        stripped = text.strip()
        if from_file:
            raise ContractError([f'the file is not JSON (line {getattr(e, "lineno", "?")}, '
                                 f'column {getattr(e, "colno", "?")})']) from None
        if not stripped or stripped.startswith(('{', '[')):
            raise ContractError([f'not JSON: {e}'[:300]]) from None
        raise FileNotFoundError(f'no such file, and not JSON text: {text[:200]!r}') from None


def load(source):
    """A Factory from a saved document: a dict, JSON text or the path of a JSON file (``str`` or ``pathlib``); format
    1.0 (validated) or the older Factory format 0.x.

    A string is read as a path when a file of that name exists; otherwise it must be JSON text. Anything that is not a
    valid document (JSON that is not an object, malformed JSON, an unknown format) raises :class:`ContractError`. A
    path that does not exist raises :class:`FileNotFoundError` (an input/output error, not a problem with a
    document). Other types, subclasses included, raise ``TypeError`` without any of their code being run. Loading
    normalises a document to the canonical form dessertfab writes (default fields are added); every field it does not
    use, at any level, is kept and written back."""
    doc = read_input(source, 'load()')
    if not isinstance(doc, dict):
        raise ContractError([f'the document is not a JSON object (got {type(doc).__name__})'])
    fmt = str(doc.get('format', ''))
    if fmt == CONTRACT:
        return to_factory(doc)
    if fmt.startswith('dessertfab/0.'):
        try:
            return _factory_from_dict(doc)
        except Exception as e:
            raise ContractError([f'could not load the document: {type(e).__name__}: {e}'[:300]]) from None
    raise ContractError([f'unknown format {fmt!r}'])


def _factory_from_dict(d: dict):
    """A Factory from its own to_dict() output (format 0.x); fields older files lack get their defaults."""
    from ._graph import Belt, Event, Factory, Group, Station
    F = Factory(mode=d.get('meta', {}).get('mode', 'import'))
    F.meta.update(copy.deepcopy(d.get('meta', {})))
    if 'created' not in d.get('meta', {}):
        F.meta.pop('created', None)
    known = set(Station.__dataclass_fields__)
    for s in d['stations']:
        F.stations.append(Station(**{k: copy.deepcopy(v) for k, v in s.items() if k in known}))
    bk = set(Belt.__dataclass_fields__)
    for b in d['belts']:
        belt = Belt(**{k: copy.deepcopy(v) for k, v in b.items() if k in bk})
        F.belts.append(belt)
        F._belt_index[(belt.src, belt.dst, belt.found_by)] = belt
    gk = set(Group.__dataclass_fields__)
    for g in d.get('groups', []):
        F.groups.append(Group(**{k: copy.deepcopy(v) for k, v in g.items() if k in gk}))
    for e in d.get('events', []):
        F.events.append(Event(**e))
    for k in ('invocations', 'ports', 'artifacts'):
        setattr(F, k, copy.deepcopy(d.get(k) or []))
    F.extras = copy.deepcopy(d.get('extras') or {})
    return F


def schema_json() -> str:
    """The JSON Schema of format 1.0 (what ``validate`` checks, minus the reference and cycle checks)."""
    return json.dumps(SCHEMA, indent=1)
