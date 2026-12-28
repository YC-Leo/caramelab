# caramelab

**An open lab for new machine-learning algorithms for prediction, and ways to combine them.**

caramelab is a developer project that explores new machine-learning methods for prediction and how they can be
combined to predict better. Each model is a separate submodule with its own method, API and documentation; models
share no state, and you can use one without the others. New methods, combinations and evaluations are welcome: see
[CONTRIBUTING.md](https://github.com/YC-Leo/caramelab/blob/main/CONTRIBUTING.md).

The first release contains two forecasting models for non-negative hourly series, 1 to 7 days ahead;
dessertfab, a tool that draws the architecture of an ML model or pipeline and shows what changed between two
versions; and CarameLens, a statistics-only audit of a dataset before any model is trained. The models run on a CPU, need no neural network and no pretrained weights, and learn each series on its
own.

> **Status: 0.1.0 beta.** The interface may still change before 1.0.

## Models

| Model | Idea | Best for | Docs |
|---|---|---|---|
| `caramelab.affogato` | Forecasts each day's total and its hourly shape separately, then corrects each lead with its recent errors | 1–7 days ahead; noisier series | [README](docs/affogato/README.md) · [guide](docs/affogato/guide.md) |
| `caramelab.crepe` | Finds past days whose lead-up looked like the recent days and averages what followed them | 1–7 days ahead; strong daily and weekly patterns | [README](docs/crepe/README.md) · [guide](docs/crepe/guide.md) |

## Tools

| Tool | What it does | Status | Docs |
|---|---|---|---|
| `caramelab.dessertfab` | Draws a model or pipeline (your own classes and functions, scikit-learn, PyTorch) as an interactive pixel-art factory page, from its objects and source code, without training or calling it; compares two versions part by part | Blueprint and comparison: beta. Recording a run: experimental | [guide](docs/dessertfab/README.md) |
| `caramelab.lens` (CarameLens) | Audits a dataset before training, with statistics only: integrity, missingness, relevance, stability between partitions, feature geometry, unexplained target structure, label review candidates, candidate features, and whether structure is shared across entities. Comprehensive or modular offline reports, evidence tables and JSON, notebook display | Beta; needs `pip install "caramelab[lens]"` | [guide](docs/lens/README.md) |

```python
from caramelab import dessertfab as fab

fab.blueprint(model).to_html('model.html')               # one call: the architecture as a page
fab.compare(old_model, new_model).to_html('diff.html')   # what changed between two versions
```

dessertfab reads code statically: a call it cannot prove is shown as `potential`, code it cannot read is drawn as an
opaque box, and the page's coverage line says how much was read. It shows inline in IPython and Jupyter; other
notebook front ends have not been tested. See [What it cannot tell you](docs/dessertfab/README.md#what-it-cannot-tell-you).

```python
from caramelab import lens

report = lens.audit(df, target="y", task="regression", roles={"entity": "store", "time": "date"},
                    deployment="known_entity_future")
report.to_bundle("audit")   # offline HTML report, CSV tables and evidence.json
```

CarameLens fits no predictive model and gives no quality score. Its findings are review candidates and conditional
statistical evidence, not a certificate of feature sufficiency, a performance bound or proof of transfer to new
entities; where a design cannot support a p-value it reports the effect and says why. See
[Limits](docs/lens/README.md#limits).

## Installation

```bash
pip install caramelab
```

Python 3.10 or newer, NumPy ≥ 1.24.4, pandas ≥ 1.5 and scikit-learn ≥ 1.2. No GPU and no compiled extensions.
CarameLens also needs SciPy and Matplotlib: `pip install "caramelab[lens]"`.

## Quick start

```python
from caramelab.affogato import Affogato
from caramelab.crepe import Crepe

# y: a pandas Series of hourly values with a DatetimeIndex
week = Affogato().fit(y).predict(horizon=168)
tomorrow = Crepe().fit(y).predict(horizon=24)
```

Both models follow the familiar `fit` / `predict` pattern and also offer `update` (add new observations; the
model refits only on its schedule, every `refit_months`, or when asked), `predict_bundle`, `forecast_many` for many series, `save` / `load`, optional external inputs (weather,
calendar or any other forecastable driver), a target resolution for count data and an optional annual memory. See
each model's README for details and benchmark results.

### One API for both models

| Call | Both models |
|---|---|
| `fit(y, timestamps, holidays, exog, exog_forecasts, exog_variables)` | Crepe also takes `retrieval_variables` |
| `predict(horizon=24, exog, exog_forecasts)` | columns forecast, lead_day, issue_date, status |
| `predict_peak(horizon=24, ...)` | columns lead_day, date, peak_time, peak_hour, then peak_value (Affogato) or peak_confidence (Crepe), status |
| `forecast_diagnostics(horizon=24, ...)`, `exog_diagnostics(horizon=24)` | one table each; `exog_diagnostics` columns stage, lead_day, variable, relevance, used, effect, train_rows |
| `update`, `describe_series`, `annual_report`, `save` / `load`, `forecast_many(df, horizon=24, ...)` | same arguments |

Uncertainty is where the models differ by design: Affogato's `predict_quantiles` gives day-part intervals from the
model's own past errors, Crepe's `predict_scenarios` gives the range of similar past situations. Neither range is
guaranteed to hold its nominal coverage on new data. Horizons are whole days, 24 to 168 hours; the default is 24 for
both. A horizon counts local calendar days, not elapsed hours: with time-zone-aware timestamps, a forecast day on
which clocks go forward has 23 rows, and one on which they go back has 24 rows, the repeated hour holding the sum of
both. Use naive or UTC timestamps if you need exactly 24 rows per day.

### scikit-learn conventions

The models are forecasters, not `X, y` estimators, so they do not go inside a scikit-learn `Pipeline` or
`GridSearchCV`. They do follow scikit-learn's conventions wherever these apply:

- all settings are constructor parameters, readable with `get_params()` and changeable with `set_params()`;
  `sklearn.base.clone(model)` returns an unfitted copy with the same settings;
- `fit` returns the model, so calls chain; `predict` never changes the model;
- using a model before `fit` raises `NotFittedError`, which is also a `sklearn.exceptions.NotFittedError`, and
  `sklearn.utils.validation.check_is_fitted` works;
- bad input raises `InputError` (a `ValueError`); unknown parameters raise `ValueError`;
- fitted models can be pickled (for example to send them to worker processes); `save` / `load` is the portable,
  pickle-free format for storing models;
- results are deterministic: the same data and settings give the same forecast, so there is no `random_state`.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Tests that take the `K` fixture run once for each model; tests of the modules both models share run once.

## Disclaimer

caramelab is an independent, open-source research and engineering project, not a commercial product or service.
It is provided "AS IS", without warranties or conditions of any kind, as set out in the Apache License, Version 2.0.
There is no guarantee of the accuracy of its predictions, or of reliability, availability, fitness for a
particular purpose, or uninterrupted operation.

Predictions, including forecasts, are estimates and may be inaccurate or unsuitable for a particular application.
Before relying on caramelab, validate it against your own data, requirements and operating conditions, and put
appropriate safeguards in place. You are responsible for the decisions you make using its outputs.

caramelab is not designed or certified for safety-critical applications, where an error could cause harm or
significant loss. Published benchmark results apply to the documented datasets, configurations and evaluation
protocols, and do not guarantee comparable performance on other data.

Maintenance, updates and support are provided voluntarily, without any guaranteed response time or service level.
Questions, bug reports and contributions are always welcome.

## License

Apache License 2.0. See [LICENSE](https://github.com/YC-Leo/caramelab/blob/main/LICENSE).
