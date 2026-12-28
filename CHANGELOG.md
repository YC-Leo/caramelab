# Changelog

All notable changes to caramelab are documented here. Versions follow semantic versioning.

## [0.1.0] - unreleased

First release, with two independent forecasting models for non-negative hourly series:

- `caramelab.affogato`: forecasts each day's total and its hourly shape separately, 1 to 7 days ahead.
- `caramelab.crepe`: retrieves what followed similar past days, 1 to 7 days ahead.

Both offer `fit` / `predict` / `update`, `predict_bundle`, `forecast_many`, `save` / `load` (no pickle), optional
external inputs, an optional target resolution for count data, optional annual memory, per-series diagnostics and
summaries. Crepe also offers scenario ranges with an optional `scenario_coverage`.

Both follow scikit-learn's conventions: `get_params` / `set_params`, `sklearn.base.clone`, `check_is_fitted`, a
`NotFittedError` that is also scikit-learn's, picklable fitted models, and type information (`py.typed`).
An API reference site is built from the docstrings.

`caramelab.lens` (CarameLens 0.1.0, beta; `pip install "caramelab[lens]"`) audits a dataset before any model is
trained, with statistics only:

- `audit(df, target=, task=, roles=, deployment=, modules=)` returns a `Report` of findings and evidence tables:
  integrity, missingness, relevance, stability, geometry, sensitivity, representation, ambiguity, label review,
  candidate features, entity learning scope, forecasting contract and user-item interactions.
- One inference design for every permutation null: the sampling unit follows the roles (row, entity, source, serial,
  or sources nested in entities), judged on the assigned rows only, and only rows the statistic uses are drawn.
  Crossed units, a value that varies only between nested sources, descriptive deployments with dependence roles,
  missing unit IDs and nulls with fewer than 1,000 distinct value arrangements withhold the p-value and keep the
  effect. Decisions follow the plus-one p-value. Sources declared without other structure give source-disjoint
  partitions, and rows with missing entity or source IDs are counted per partition.
- `candidate_origin=` names the kind of restoration (external, derived, unknown); `report.label_review(by=)` ranks by
  the neighbour margin, the class profile or both, with a cue-agreement table and no composite score.
- Shift bounds name their sampling basis (random rows, random entities, declared entities or time blocks) and use a
  family-wise permutation bound; without a declared sampling unit the bound is withheld. Work is checked against
  explicit budgets before it starts.
- One as-of time contract: decisions are made at the origin (or time), labels are usable once known, and rows whose
  labels are not yet known, or whose availability is unknown, are dropped and counted.
- Neighbour statistics never match a row to an exact duplicate or to a row from the same `source`.
- Entity learning scope separates the entity prior from feature association, checks within-entity relationship
  directions (numeric, categorical and multiclass), and reports cold start only with enough unseen entities.
- Candidate restoration and the context finder must beat permutation nulls; p-value columns say what they mean.
- Label review ranks rows by neighbour margin and a class-profile cue, with row ids and optional thumbnails.
- Task adapters for regression, classification, unsupervised data and forecasting (validated); recommendation and
  ranking (coverage statistics only); other tasks get generic checks behind a capability gate.
  `lens.capabilities()` lists them.
- Modular reports lead with the requested modules and keep *skipped*, *not supported* and *not assessed* apart.
- Comprehensive and modular reports: offline HTML, CSV tables and a versioned `evidence.json` (schema 1.0); in
  notebooks a report, its sections, tables (`frame`) and figures (`figure`) display directly.
- Command line: `python -m caramelab.lens data.csv --target y ...`.

`caramelab.dessertfab` (beta) draws the architecture of a model or ML pipeline as an interactive page and compares
two versions:

- `blueprint(obj)` reads an object, class or function (your own code, scikit-learn, PyTorch; others through
  adapters) without training, predicting or calling it, and draws its parts, settings, methods, helpers and calls.
  Calls that cannot be proven are marked `potential`; unreadable code is drawn opaque and counted in a coverage line.
- `compare(a, b)` reports added, removed, retyped, rewired and edited parts with stable keys.
- Pages work offline as one HTML file, with themes and three detail levels; blueprints, comparisons and declared
  `Graph`s also show inline in IPython and Jupyter.
- Blueprints save as a versioned JSON document (contract 1.0) by default; the earlier layout is still read, and
  written with `to_json(contract=False)`.
- Recording a run (`dessertfab.experimental.record`) is experimental and may change.

Requires NumPy 1.24.4 or newer. The OpenBLAS library bundled with NumPy 1.23 wheels (0.3.20) returns wrong results for
linear solves (`numpy.linalg.solve`) on processors with AVX-512 BF16 support when it selects its Cooperlake kernel
(for example, recent Intel Xeon servers), which silently distorts forecasts.
