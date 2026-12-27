"""compare(before, after): what changed between two blueprints.

Works on saved documents alone: neither revision's code is imported or run, and only known input types are accepted,
checked exactly (a Factory, a Graph, a contract document, JSON text, or the path of a saved file as ``str`` or
``pathlib``); anything else, subclasses included, raises ``TypeError`` without being read. Text and paths are read as
:func:`load` reads them.

Components are matched by the identity you declared (``station(id=...)`` or ``labels``), otherwise by their automatic
``key`` (the class, then the attribute or step names leading to a part; ``#name`` for methods; ``module.name`` for
helpers). For each matched component the comparison reports what it can show, and says what it cannot:

* ``added`` / ``removed``: on one side only, and the other side read the place where it would be completely (an object
  whose source was not read, is opaque, was cut short or is described by an authoritative adapter cannot show that a
  method is missing: such cases are ``unknown``);
* ``moved``: the same declared identity at another place, or a declared component (a :class:`Graph` step) in another
  room;
* ``type``: another class at the same place (``Ridge`` replaced by ``Lasso``); ``role``: another declared role;
* ``implementation``: the structural code fingerprints differ; ``constants``: module-level constants the code uses
  differ (``FACTOR = 2`` became ``3``);
* ``settings``, ``docs``, ``stage``: as named;
* ``rewired``: its links differ: which components it calls, passes data or state to or from, of which kind, through
  which named ports, whether a link is marked as a loop, how many links of the same kind join the same two
  components, and how its parts are arranged or looped. ``evidence``: the same links, read with another certainty (a
  call that became conditional);
* ``unknown``: the comparison cannot tell, with the reason (source not read or not readable on one side, including a
  part inside an object that could not be read, at any depth; a key given twice; positions in a list that may have
  been reordered; constants hidden because they look like secrets, which can never be shown equal).

A removed component and an added one with the same code are listed in ``possible_renames``; they are not matched.
``limits`` lists what no comparison of two blueprints can establish (fingerprints are structural; library code,
module-level objects and calls that could not be followed are not compared).
"""
from __future__ import annotations

import collections
import copy
import json
import re

from . import _safe
from ._contract import CONTRACT, ContractError, validate

CHANGES = ('added', 'removed', 'moved', 'type', 'role', 'implementation', 'constants', 'settings', 'docs', 'stage',
           'rewired', 'evidence')
_SLOT = re.compile(r'^(.*)\[(\d+)\]$')
_USER_INVENTORY = ('complete', 'limited', 'not read', 'opaque', 'adapter')


def _document(x) -> dict:
    """A format 1.0 document from a Factory, a Graph, a document, JSON text or a path. Types are checked exactly
    (``type(x) is ...``) before anything is read, so a subclass or an object of another type never has any of its code
    run: it raises ``TypeError``. Text and paths are read exactly as :func:`load` reads them."""
    from ._contract import read_input
    from ._declare import Graph
    from ._graph import Factory
    t = type(x)
    if t is Factory or t is Graph:
        return x.to_contract()
    try:
        x = read_input(x, 'compare()')
    except TypeError:
        raise TypeError(f'compare() takes Factories, Graphs, contract documents, JSON text or paths to saved files '
                        f'(exact types, not subclasses), not {_safe.name(t)}') from None
    if type(x) is not dict:
        x = dict(x) if type(x) is collections.OrderedDict else x
    if type(x) is not dict:
        raise ContractError([f'the document is not a JSON object (got {type(x).__name__})'])
    if x.get('format') == CONTRACT:
        problems = validate(x)
        if problems:
            raise ContractError(problems)
        return copy.deepcopy(x)
    if str(x.get('format', '')).startswith('dessertfab/0.'):
        from ._contract import load
        return load(x).to_contract()
    raise ContractError([f'unknown format {x.get("format")!r}'])


class _Side:
    def __init__(self, doc, label):
        self.doc, self.label = doc, label
        comps = doc.get('components') or []
        self.by_id = {c['id']: c for c in comps}
        self.auto = {c['id']: (c.get('key') or c['id']) for c in comps}
        self.match = {c['id']: (c.get('identity') or self.auto[c['id']]) for c in comps}
        self.count: dict = {}
        for k in self.match.values():
            self.count[k] = self.count.get(k, 0) + 1
        self.by_key = {self.match[c['id']]: c for c in comps if self.count[self.match[c['id']]] == 1}
        self.by_auto = {self.auto[c['id']]: c for c in comps}
        cov = doc.get('coverage') or (doc.get('meta') or {}).get('coverage') or {}
        self.coverage = cov
        self.source_read = cov.get('source') is not False
        port_name = {p['id']: p.get('name') for p in doc.get('ports') or []}
        self.parent: dict = {}                                # key -> key of the component whose room holds it
        conts = {c['id']: c for c in doc.get('containers') or []}
        for g in conts.values():
            owner = self.match.get(g.get('component'))
            for m in g.get('members') or ():
                if m in self.match and owner is not None:
                    self.parent[self.match[m]] = owner
        self.links: dict = {k: {} for k in self.by_key}       # key -> {signature: evidence}
        self.many: dict = {}                                  # key -> {signature: how many links have it}
        self.callers: dict = {}
        for e in doc.get('edges') or []:
            a, b = self.match.get(e['src']), self.match.get(e['dst'])
            if a is None or b is None:
                continue
            declared = e['evidence'] == 'declared'          # a declared link's label and count are what the user drew
            label = e.get('label', '') if e['kind'] == 'state' or declared else ''
            ports = (port_name.get(e.get('src_port')), port_name.get(e.get('dst_port')), bool(e.get('loop')))
            for key, sig in ((a, ('to', b, e['kind'], label) + ports), (b, ('from', a, e['kind'], label) + ports)):
                if key in self.links:
                    old = self.links[key].get(sig)
                    self.links[key][sig] = 'inferred' if old in ('inferred', 'observed') else e['evidence']
                    if e['evidence'] in ('observed', 'declared'):
                        self.links[key][sig] = e['evidence']
                    m = self.many.setdefault(key, {})
                    n = e.get('count')
                    m[sig] = m.get(sig, 0) + (n if declared and type(n) is int and n > 0 else 1)
            if e['kind'] == 'call':
                self.callers.setdefault(b, set()).add(a)
        for g in conts.values():                              # how parts are arranged: loops count as structure
            k = self.match.get(g.get('component'))
            if k in self.links and g.get('loop'):
                loop = g['loop']
                self.links[k][('loop', json.dumps(loop, sort_keys=True, default=str), 'container', '', None, None,
                               False)] = 'declared'

    def inventory(self, key):
        c = self.by_key.get(key) or self.by_auto.get(key)
        return (c or {}).get('inventory')

    def nearest(self, auto):
        """The nearest ancestor of automatic key `auto` that exists on this side: (its key, [absent keys between]).
        Ancestors: a method's owner object, then each part's container object (``a/b/c`` -> ``a/b`` -> ``a``)."""
        between, k = [], auto
        while True:
            if '#' in k:
                k = k.rsplit('#', 1)[0]
            elif '/' in k:
                k = k.rsplit('/', 1)[0]
            else:
                return None, between
            if k in self.by_auto:
                return k, between
            between.append(k)

    def owners(self, key):
        """Automatic keys of the objects a method belongs to; for a helper function, of the objects whose methods
        call it (through other helpers too)."""
        c = self.by_key.get(key, {})
        auto = c.get('key') or key
        if '#' in auto:
            return {auto.rsplit('#', 1)[0]}
        if c.get('kind') != 'function':
            return set()
        out, seen, todo = set(), {key}, list(self.callers.get(key, ()))
        while todo:
            k = todo.pop()
            if k in seen:
                continue
            seen.add(k)
            a = (self.by_key.get(k) or {}).get('key') or k
            if '#' in a:
                out.add(a.rsplit('#', 1)[0])
            else:
                todo += list(self.callers.get(k, ()))
        return out


_PARTS_UNSEEN = ('opaque', 'limited', 'adapter')         # inventories where parts (child objects) may be missing


def _absent_reason(there: _Side, c: dict):
    """Why `there` cannot show that component `c` (of the other side) is missing; None when its absence is real.

    The nearest ancestor that `there` has decides: when it is the direct owner, its inventory says whether its methods
    (or parts) were all read; when parts in between are missing too, they are missing because that ancestor could not
    show its parts, or they were really removed with everything inside them."""
    kind, auto = c.get('kind'), c.get('key') or c['id']
    if kind in ('method', 'function') and not there.source_read:
        return f'the source was not read in the {there.label} blueprint (source=False)'
    anc, between = there.nearest(auto)
    if anc is None:                                       # no ancestor there at all: another root
        return None
    inv = there.inventory(anc)
    if between:                                           # c's owner, or a part on the way, is missing too
        if inv in _PARTS_UNSEEN:
            return (f'{between[-1]} is not in the {there.label} blueprint, and the parts of {anc} were not all read '
                    f'there (inventory: {inv})')
        return None
    if kind == 'method':
        if inv is not None and inv != 'complete':
            return f'the methods of {anc} were not all read in the {there.label} blueprint (inventory: {inv})'
        if inv is None:
            return f'{anc} has no method inventory in the {there.label} blueprint'
    if kind in ('object', 'external') and inv in _PARTS_UNSEEN:
        return f'the parts of {anc} were not all read in the {there.label} blueprint (inventory: {inv})'
    return None


def _unseen_owner(there: _Side, owner) -> bool:
    """Whether `there` may have object `owner` (or its methods) without showing it."""
    if owner in there.by_auto:
        return there.inventory(owner) not in (None, 'complete', 'library')
    anc, _ = there.nearest(owner + '#')
    return anc is not None and there.inventory(anc) in _PARTS_UNSEEN


def _code(c):
    return c.get('code') or {}


def _fp(c):
    return _code(c).get('fingerprint')


def _unreadable(c):
    """Why a component's own code cannot be compared on this side, or None."""
    inv = c.get('inventory')
    if c.get('opaque') or inv == 'opaque':
        return 'its source is not available'
    if inv == 'not read':
        return 'its source was not read'
    if c.get('kind') in ('method', 'function') and not _fp(c):
        return 'its source was not read'
    if inv == 'adapter':
        return 'an authoritative adapter describes it (its methods were not read)'
    return None


class Comparison:
    """What changed between two blueprints. ``changes``: one dict per (key, change) with ``before`` and ``after``;
    ``unknown``: keys the comparison cannot judge, each with a ``reason``; ``possible_renames``: removed and added
    components with the same code, not matched; ``limits``: what the comparison cannot establish at all. ``before``
    and ``after`` are the two documents."""

    def __init__(self, before: dict, after: dict):
        self.before, self.after = before, after
        A, B = _Side(before, 'before'), _Side(after, 'after')
        changes, unknown = [], {}

        later: dict = {}                       # unknown, but its other changes are still compared

        def note(key, reason):
            unknown.setdefault(key, reason)

        def change(key, kind, a, b):
            changes.append(dict(key=key, change=kind, before=a, after=b))

        for side in (A, B):
            for k, n in sorted(side.count.items()):
                if n > 1:
                    note(k, f'the key is given to {n} components in the {side.label} blueprint')
        both = sorted(set(A.by_key) & set(B.by_key))
        self._reorders(A, B, both, note)
        for here, there, kind in ((A, B, 'removed'), (B, A, 'added')):
            for k in sorted(set(here.by_key) - set(there.by_key)):
                if k in unknown:
                    continue
                c = here.by_key[k]
                hidden = _absent_reason(there, c)
                if hidden is None and c.get('kind') == 'function':
                    bad = [o for o in here.owners(k) if _unseen_owner(there, o)]
                    if bad:
                        hidden = (f'the methods of {", ".join(sorted(bad))} were not all read in the {there.label} '
                                  'blueprint')
                if hidden:
                    note(k, hidden)
                else:
                    change(k, kind, None if kind == 'added' else _brief(c), _brief(c) if kind == 'added' else None)
        for k in both:
            a, b = A.by_key[k], B.by_key[k]
            if (a.get('key') or k) != (b.get('key') or k):
                change(k, 'moved', a.get('key'), b.get('key'))
            if k in unknown:
                continue
            if a.get('kind') in ('object', 'external') and a.get('qualname') != b.get('qualname'):
                change(k, 'type', a.get('qualname'), b.get('qualname'))
            elif a.get('role') != b.get('role') and a.get('origin') == 'declared' == b.get('origin'):
                change(k, 'role', a.get('role'), b.get('role'))
            why = [f'{_unreadable(x)} in the {s} blueprint' for x, s in ((a, 'before'), (b, 'after')) if _unreadable(x)]
            fa, fb = _fp(a), _fp(b)
            if why and (fa or fb or a.get('inventory') in _USER_INVENTORY or b.get('inventory') in _USER_INVENTORY):
                note(k, 'its code cannot be compared: ' + '; '.join(why))
            elif fa and fb and fa != fb:
                change(k, 'implementation', fa, fb)
            ca, cb = _code(a).get('constants') or {}, _code(b).get('constants') or {}
            ha, hb = set(_code(a).get('redacted') or ()), set(_code(b).get('redacted') or ())
            whole = {h for h in ha | hb if '.' not in h and '[' not in h}       # a constant hidden as a whole
            diff = sorted(x for x in set(ca) | set(cb) if x not in whole and ca.get(x, _MISSING) != cb.get(x, _MISSING))
            if diff:
                change(k, 'constants', {x: ca[x] for x in diff if x in ca}, {x: cb[x] for x in diff if x in cb})
            if ha or hb:
                later.setdefault(k, 'it uses values hidden because they look like secrets (' +
                                 ', '.join(sorted(ha | hb)[:5]) + '): whether they changed cannot be told')
            declared = a.get('origin') == 'declared' or b.get('origin') == 'declared'
            if declared and A.parent.get(k) != B.parent.get(k):
                change(k, 'moved', A.parent.get(k), B.parent.get(k))
            sa, sb = a.get('settings') or {}, b.get('settings') or {}
            diff = sorted(x for x in set(sa) | set(sb) if sa.get(x, _MISSING) != sb.get(x, _MISSING))
            if diff:
                change(k, 'settings', {x: sa[x] for x in diff if x in sa}, {x: sb[x] for x in diff if x in sb})
            if (a.get('doc') or None) != (b.get('doc') or None):
                change(k, 'docs', a.get('doc'), b.get('doc'))
            if 'stages' in a and 'stages' in b and a['stages'] != b['stages']:
                change(k, 'stage', a['stages'], b['stages'])
        skip = set(unknown)
        for k in both:
            if k in skip:
                continue
            la = {s: e for s, e in A.links.get(k, {}).items() if s[1] not in skip}
            lb = {s: e for s, e in B.links.get(k, {}).items() if s[1] not in skip}
            ma, mb = A.many.get(k, {}), B.many.get(k, {})
            count = sorted((s for s in set(la) & set(lb) if ma.get(s, 1) != mb.get(s, 1)), key=_order)
            if set(la) != set(lb) or count:
                if _unreadable(A.by_key[k]) or _unreadable(B.by_key[k]):
                    note(k, 'its links cannot be compared: its source was not read on one side')
                    continue
                change(k, 'rewired',
                       sorted(map(_sig, set(la) - set(lb))) + [_sig(s) + [f'x{ma.get(s, 1)}'] for s in count],
                       sorted(map(_sig, set(lb) - set(la))) + [_sig(s) + [f'x{mb.get(s, 1)}'] for s in count])
            else:
                ev = sorted((s for s in la if la[s] != lb[s]), key=_order)
                if ev:
                    change(k, 'evidence', [_sig(s) + [la[s]] for s in ev], [_sig(s) + [lb[s]] for s in ev])
        for k, r in later.items():
            unknown.setdefault(k, r)
        order = {c: i for i, c in enumerate(CHANGES)}
        self.changes = sorted(changes, key=lambda x: (x['key'], order[x['change']]))
        self.unknown = [dict(key=k, reason=r) for k, r in sorted(unknown.items())]
        removed = {x['key']: _fp(A.by_key[x['key']]) for x in self.changes if x['change'] == 'removed'}
        added = {x['key']: _fp(B.by_key[x['key']]) for x in self.changes if x['change'] == 'added'}
        self.possible_renames = [dict(removed=r, added=a) for r, fr in sorted(removed.items())
                                 for a, fa in sorted(added.items()) if fr and fr == fa]
        self.limits = _limits(A, B, self.unknown)
        self._both = both

    @staticmethod
    def _reorders(A, B, both, note):
        """Positions in a list (``models[0]``, ``models[1]``) are identities only by position: when the same parts
        appear at other positions, a reorder cannot be told from changed settings. Such slots are unknown."""
        groups: dict = {}
        for k in both:
            if A.by_key[k].get('identity') or B.by_key[k].get('identity'):
                continue
            m = _SLOT.match(k)
            if m:
                groups.setdefault(m.group(1), []).append(k)
        for prefix, keys in groups.items():
            if len(keys) < 2:
                continue
            sa = {k: _signature(A.by_key[k]) for k in keys}
            sb = {k: _signature(B.by_key[k]) for k in keys}
            moved = [k for k in keys if sa[k] != sb[k]]
            if moved and sorted(sa.values()) == sorted(sb.values()):
                for k in moved:
                    note(k, f'the parts in {prefix} appear in a different order: positions alone cannot tell a '
                            'reorder from changed settings (give them ids with station(id=...) to match them)')
                    for x in both:
                        if x.startswith(k + '/') or x.startswith(k + '#'):
                            note(x, f'inside {k}, whose position may have changed')

    def status(self) -> dict:
        """{key: the most important change} (in the order of CHANGES), or 'unknown'."""
        out = {}
        for x in self.changes:
            out.setdefault(x['key'], x['change'])
        for u in self.unknown:
            out.setdefault(u['key'], 'unknown')
        return dict(sorted(out.items()))

    def summary(self) -> dict:
        """How many components changed in each way, how many could not be judged, and how many were compared and
        found unchanged in everything that could be compared (see ``limits``)."""
        out = {c: 0 for c in CHANGES}
        for x in self.changes:
            out[x['change']] += 1
        out['unknown'] = len(self.unknown)
        touched = {x['key'] for x in self.changes} | {u['key'] for u in self.unknown}
        out['unchanged'] = sum(k not in touched for k in self._both)
        return out

    def to_dict(self) -> dict:
        return dict(format='dessertfab-comparison/1.1', summary=self.summary(), changes=self.changes,
                    unknown=self.unknown, possible_renames=self.possible_renames, limits=self.limits)

    def to_json(self, path=None, indent=1) -> str:
        """The comparison as JSON text (the same text for the same two documents, in any process)."""
        text = json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)
        if path is not None:
            with open(path, 'w', encoding='utf-8') as f:
                f.write(text)
        return text

    def _repr_html_(self) -> str:
        """Shown inline in Jupyter and IPython: the comparison page in a sandboxed frame."""
        from ._render import frame
        return frame(self.to_html(), title='dessertfab comparison')

    def to_html(self, path=None, **kwargs) -> str:
        """The ``after`` blueprint as a page with every change marked, removed parts drawn as outlines, and a table of
        changes (written to ``path``)."""
        from ._render import to_html
        doc = copy.deepcopy(self.after)
        A = _Side(self.before, 'before')
        doc['meta']['diff'] = self.status()
        doc['meta']['diff_rows'] = [dict(key=x['key'], change=x['change'], detail=_detail(x)) for x in self.changes] + \
            [dict(key=u['key'], change='unknown', detail=u['reason']) for u in self.unknown]
        doc['meta']['diff_removed'] = [dict(key=x['key'], name=A.by_key[x['key']].get('name'),
                                            kind=A.by_key[x['key']].get('kind'), parent=A.parent.get(x['key']))
                                       for x in self.changes if x['change'] == 'removed']
        doc['meta']['diff_limits'] = self.limits
        kwargs.setdefault('title', 'dessertfab · comparison')
        return to_html(doc, path, **kwargs)

    def __repr__(self):
        s = self.summary()
        parts = [f'{n} {c}' for c, n in s.items() if n and c != 'unchanged']
        return f'<Comparison: {", ".join(parts) or "no changes"}; {s["unchanged"]} unchanged>'


_MISSING = object()


def _signature(c):
    return json.dumps([c.get('qualname'), c.get('settings') or {}, _fp(c), (c.get('doc') or {}).get('summary')],
                      sort_keys=True, default=str)


def _order(s):
    """A sort key for link signatures that mix names and None (an unnamed port): None sorts first, then text."""
    return tuple((x is not None, str(x) if x is not None else '') for x in s)


def _sig(s):
    direction, other, kind, label, sp, dp, loop = s
    out = [direction, other, kind]
    if label:
        out.append(f'attribute {label}')
    if sp or dp:
        out.append(f'ports {sp or "-"}->{dp or "-"}')
    if loop:
        out.append('in a loop')
    return out


def _brief(c):
    return dict(name=c.get('name'), kind=c.get('kind'), role=c.get('role'))


def _limits(A, B, unknown) -> list:
    out = ['Code is compared by structural fingerprints of its syntax (docstrings, comments and layout ignored): the '
           'same fingerprint means the same code, not proven identical behaviour, and a different one does not prove '
           'different results.',
           'Calls, data and state links are read from the source, not observed in a run.',
           'Library classes are compared by class and settings; their own code is not compared.']
    la, lb = (A.doc.get('meta') or {}).get('libraries') or {}, (B.doc.get('meta') or {}).get('libraries') or {}
    diff = [f'{k} {la.get(k, "-")} -> {lb.get(k, "-")}' for k in sorted(set(la) | set(lb)) if la.get(k) != lb.get(k)]
    if diff:
        out.append('Library versions differ: ' + ', '.join(diff) + '.')
    ext = {}
    for side in (A, B):
        for c in side.doc.get('components') or []:
            for n in _code(c).get('external') or ():
                ext.setdefault(n, c.get('name'))
    if ext:
        out.append('Module-level objects used by the code are not compared: ' +
                   ', '.join(f'{n} (used in {u})' for n, u in sorted(ext.items())) + '.')
    out.append('Run counts (how often a link was used in recorded runs) are not compared; links read from source are '
               'compared by whether they exist, declared links by their label and count.')
    for side in (A, B):
        n = 0
        for f in ('unresolved_calls', 'not_followed'):
            v = side.coverage.get(f, 0)
            if type(v) is int and v >= 0:
                n += v
            else:
                out.append(f'The {side.label} blueprint\'s coverage {f} is not a count ({_safe.name(type(v))}); '
                           'calls it could not follow may be missing from the comparison.')
        if n:
            out.append(f'{n} call(s) in the {side.label} blueprint could not be followed and are not compared (see '
                       'each component\'s unresolved list).')
        if not side.source_read:
            out.append(f'The source was not read in the {side.label} blueprint: its methods and helpers are unknown.')
    if unknown:
        out.append(f'{len(unknown)} component(s) could not be compared (see unknown).')
    return out


def _detail(x) -> str:
    ch, a, b = x['change'], x['before'], x['after']
    if ch in ('settings', 'constants'):
        keys = sorted(set(a) | set(b))
        return '; '.join(f'{k}: {a.get(k, "—")!r} → {b.get(k, "—")!r}' for k in keys)[:300]
    if ch == 'stage':
        return f'{", ".join(a) or "none"} → {", ".join(b) or "none"}'
    if ch == 'implementation':
        return f'code {a[:8]} → {b[:8]}'
    if ch in ('type', 'role', 'moved'):
        return f'{a} → {b}'
    if ch == 'docs':
        return f'{(a or {}).get("summary", "no docstring")!r} → {(b or {}).get("summary", "no docstring")!r}'[:300]
    if ch in ('rewired', 'evidence'):
        fmt = lambda xs: ', '.join(' '.join(str(p).rsplit('/', 1)[-1] for p in s) for s in xs)  # noqa: E731
        if ch == 'evidence':
            return f'{fmt(a)} → {fmt(b)}'[:300]
        return ((f'lost: {fmt(a)}' if a else '') + ('; ' if a and b else '') + (f'gained: {fmt(b)}' if b else ''))[:300]
    return (a or b or {}).get('kind') or ''


def compare(before, after) -> Comparison:
    """What changed from `before` to `after`: two blueprints as Factories, Graphs, contract documents, JSON text or
    paths to saved files. Nothing of either model is imported or run. See :class:`Comparison`."""
    return Comparison(_document(before), _document(after))
