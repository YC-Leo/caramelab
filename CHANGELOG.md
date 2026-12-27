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
