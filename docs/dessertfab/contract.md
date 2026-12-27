# The saved document format (contract 1.0)

`Factory.to_json()` writes a JSON document in this format, and `dessertfab.load()` reads it back. Use it to keep a
blueprint next to the code it describes, to compare versions later with `fab.compare`, or to produce a blueprint
from another tool.

The machine-readable schema is
[contract-1.0.schema.json](https://raw.githubusercontent.com/YC-Leo/caramelab/main/docs/dessertfab/contract-1.0.schema.json)
(JSON Schema 2020-12). The schema checks shapes only. `dessertfab.validate(doc)` checks the shapes as well as the rules
below, and returns a list of problems (empty when the document is valid). It never raises.

```python
import json
from caramelab import dessertfab as fab

doc = json.load(open('bp.json'))
problems = fab.validate(doc)        # [] when valid
bp = fab.load('bp.json')            # raises fab.ContractError (with .problems) when not valid
```

## Top level

| field | required | what it holds |
|---|---|---|
| `format` | yes | always `"dessertfab-contract/1.0"` |
| `meta` | yes | how the document was made: `mode` (required), `python`, `created`, `title`, `libraries`, `architecture`, `adapters`, `warnings`, and for comparisons the `diff*` fields |
| `components` | yes | the parts: models, functions, methods, inputs, outputs, external objects |
| `edges` | yes | the links between components |
| `containers` | no | which components sit inside which (a nested model and its parts) |
| `ports`, `artifacts`, `invocations`, `events` | no | named inputs and outputs, values passed along, and calls and timings (written only by the experimental recorder) |
| `coverage` | no | what could and could not be read (see below) |
| `views` | no | display hints for the page; ignored by validation |

`meta.mode` is one of:

- `structure`: read from objects and source;
- `declared`: written by hand;
- `import`: loaded from another format;
- `trace` or `hybrid`: from the experimental recorder.

## Components

Required: `id`, `name` and `kind`. `kind` is one of `object`, `function`, `method`, `input`, `output` or `external`.

Commonly used optional fields:

| field | meaning |
|---|---|
| `key` | a stable identity across versions, used by `compare` to match parts (for example `Stack.blender`) |
| `role`, `family` | what the part does (for example `model`, `scale`, `pipeline`; `fab.ROLES` lists them all) and its library family |
| `settings` | the part's settings as plain values. `changed` lists those that differ from the defaults; `defaults_unknown` lists those whose default could not be read |
| `origin` | `discovered` (read from objects or code), `declared` (named by you) or `observed` (seen in a run) |
| `inventory` | how completely the part was read: `complete`, `limited`, `not read`, `opaque`, `adapter` or `library` |
| `doc` | `summary` and `text` from the docstring; `inherited` is true when the docstring comes from a parent class |
| `code` | the source location (`path`, `start`, `end`), a `fingerprint` of the code, and the names of `external` objects it uses |
| `fitted` | `true`, `false`, `"partial"` or `null` (unknown) |
| `opaque` | the object hooks attribute access, so it was not looked inside |
| `unresolved` | calls that could not be tied to a part, explained in plain words |
| `state` | attributes the code `writes` and `reads` |

Values that look like secrets (tokens, passwords, keys) are replaced before saving. The names of replaced values are
listed under `code.redacted`.

## Edges and how sure each link is

Required: `id`, `kind`, `src`, `dst`, `source` and `evidence`.

`kind` is one of:

| kind | meaning |
|---|---|
| `data` | a value flows from `src` to `dst` |
| `call` | `src` calls `dst` |
| `control` | `dst` runs only after or because of `src` |
| `depends` | `dst` needs `src`, with no flow claimed |
| `state` | linked through a stored attribute: one writes it, the other reads it |

`evidence` says how the link is known. `source` says which reader produced it.

| evidence | meaning | allowed sources |
|---|---|---|
| `declared` | you said so | `declared`, `structure`, `adapter`, `annotation` |
| `inferred` | read from the code: this call is made | `source` |
| `potential` | read from the code: this call may be made, for example inside a branch | `source` |
| `observed` | seen in a run | `trace`, `return`, `control` |
| `unknown` | not established | any |

The validator enforces these pairings:

- A link read from source can never claim `observed`.
- A `structure` document can never contain `observed` links.
- A `declared` document contains only declared links.
- When `evidence_counts` is given, `evidence` must be the strongest of its counts, and the counts must add up to
  `count`.

## Containers

Each container has an `id`, a `component` (the outer part) and `members`. A component sits in at most one
container, and containers may not form a cycle. `loop` optionally describes a repeated body.

## Coverage

`coverage` is a free-form summary of what the reader could and could not see. Typical entries are unresolved calls,
calls that were not followed, opaque objects, and parts that were not read. A blueprint with empty coverage is not
proof that nothing was missed: see "What it cannot tell you" in the [guide](README.md).

## Compatibility and extensions

- `to_json(contract=False)` writes the older internal format (`dessertfab/0.x`). `load()` reads both formats.
- Fields that are not listed here are kept as they are and are not validated. Name your own fields with a prefix
  (for example `x_myteam_owner`) so that they cannot clash with fields added later.
- A future 1.x release may add optional fields. A change that removes or redefines a field will change the `format`
  string.
