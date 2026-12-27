# dessertfab: see and compare the architecture of ML pipelines

dessertfab draws a model or ML pipeline as a pixel-art dessert factory: stages are floors, algorithm blocks are prep
lines, and methods and helpers are work benches. It works with scikit-learn, PyTorch and your own Python classes and
functions, wired however you like, and it can tell you what changed between two versions. Nothing is trained,
predicted or called to draw it: dessertfab reads the objects you give it and the source code of your own code.

It is meant for ML developers, researchers, educators and students who want to:

- understand what a training or inference pipeline actually does, including one that is only half written;
- explore a custom algorithm, or a composition of existing ones, and see how its parts are connected and used;
- review an architectural change, made by a person or by an AI coding agent, part by part;
- compare blueprints across versions, and explain an architecture to others.

dessertfab is a development and teaching tool. It is not a production orchestrator, a monitoring system or an
observability platform, and a blueprint is not a record of what ran (see
[A blueprint is not a run](#a-blueprint-is-not-a-run)).

> **Status:** beta. Blueprints and comparisons are supported; the saved document format is contract 1.0
> ([format reference](contract.md)). Recording a run (`dessertfab.experimental.record`) is experimental and may
> change.

## Install

dessertfab is part of caramelab and needs nothing beyond caramelab's own dependencies (NumPy, pandas, scikit-learn):

```bash
pip install caramelab
```

Optional, only for the features that use them:

| For | Install |
|---|---|
| PyTorch models | `torch` |
| XGBoost models | `xgboost` |
| reading models stored in MLflow, and saving pages to MLflow runs | `pip install "caramelab[mlflow]"` |
| reading pickled models from cloud storage | `pip install "caramelab[cloud]"` plus your provider's fsspec package |
| showing pages inside notebooks | IPython or Jupyter |

## A model of your own

Save this as `my_model.py`:

```python
# file: my_model.py
"""A small regressor: scale, smooth, fit a line."""
import numpy as np

SMOOTHING = 3


def standardize(X, mean, std):
    """Scale features to zero mean and unit variance."""
    return (X - mean) / std


def smooth(X):
    """Moving average over SMOOTHING rows."""
    k = np.ones(SMOOTHING) / SMOOTHING
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode='same'), 0, X)


class MyRegressor:
    """Least squares on smoothed, standardized features."""

    def fit(self, X, y):
        """Learn the scaling and the coefficients."""
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-9
        Z = smooth(standardize(X, self.mean_, self.std_))
        self.coef_ = np.linalg.lstsq(Z, y, rcond=None)[0]
        return self

    def predict(self, X):
        """Apply the learned scaling and coefficients."""
        Z = smooth(standardize(X, self.mean_, self.std_))
        return Z @ self.coef_
```

Draw it and save it:

```python
from caramelab import dessertfab as fab
import my_model

bp = fab.blueprint(my_model.MyRegressor())
bp.to_html('my_model.html')     # open in a browser
bp.to_json('v1.json')           # the saved blueprint (contract 1.0), for comparing later
```

The model does not need to be fitted, and no data is used. The page shows:

- **Floors:** the stages, read from method names (`fit` is training, `predict` is inference).
- **Prep lines:** the algorithm blocks. Each public method is grouped with the helpers only it uses, and helpers
  used by several methods are grouped as "shared by fit, predict".
- **Lines and belts:** how sure each link is. Solid means every path through the code makes the call. Dashed means
  only some paths make it (inside an `if`, a loop or a `try`). The brown dotted pipe is state: `fit` stores
  `self.coef_` and `predict` reads it. The source cannot prove which one runs first, so state links are never
  drawn as certain.

Click any block or machine to see its docstring, the file and lines it comes from, and what it uses. Use
**Detail** to open the blocks (2) or show every private helper (3), and **Find** to jump to a name.

### How sure each link is

Every link carries its evidence, so the page never presents a guess as a fact:

| Evidence | Where it comes from | Drawn as |
|---|---|---|
| `declared` | you said so: a `Graph`, `fab.station(...)` or `labels=` | solid |
| `inferred` | read from source: the call or hand-over happens on every path that completes | solid |
| `potential` | read from source: it happens on some paths only (an `if`, a loop, a `try`, state between methods) | dashed |
| `observed` | seen in a recorded run (experimental recording only) | solid |

Parts are marked by how they were found (`origin`: discovered from your objects and source, declared by you, or
observed in a run). What could not be resolved is never drawn as a link: calls through `getattr`, stored callables
and module-level objects are listed as notes on the machine, objects whose reading would run their code are drawn as
opaque boxes, and the page's coverage line counts both.

## Compare two versions

Now edit `my_model.py`: set `SMOOTHING = 5` and stop smoothing in `predict`:

```python
# file: my_model.py
"""A small regressor: scale, smooth, fit a line."""
import numpy as np

SMOOTHING = 5


def standardize(X, mean, std):
    """Scale features to zero mean and unit variance."""
    return (X - mean) / std


def smooth(X):
    """Moving average over SMOOTHING rows."""
    k = np.ones(SMOOTHING) / SMOOTHING
    return np.apply_along_axis(lambda c: np.convolve(c, k, mode='same'), 0, X)


class MyRegressor:
    """Least squares on smoothed, standardized features."""

    def fit(self, X, y):
        """Learn the scaling and the coefficients."""
        self.mean_, self.std_ = X.mean(0), X.std(0) + 1e-9
        Z = smooth(standardize(X, self.mean_, self.std_))
        self.coef_ = np.linalg.lstsq(Z, y, rcond=None)[0]
        return self

    def predict(self, X):
        """Apply the learned scaling and coefficients."""
        Z = standardize(X, self.mean_, self.std_)
        return Z @ self.coef_
```

Blueprint the edited code (in a new Python session, or after reloading the module), then compare the two saved
files. Neither version has to be importable when you compare:

```python
import importlib
importlib.reload(my_model)
fab.blueprint(my_model.MyRegressor()).to_json('v2.json')

diff = fab.compare('v1.json', 'v2.json')
print(diff.summary())        # how many parts changed in each way
print(diff.status())         # {component: its most important change}
diff.to_html('diff.html')    # the new version, with changed parts outlined and removed parts faded
```

A comparison reports these changes:

| Change | Meaning |
|---|---|
| `added`, `removed` | the part exists on one side only, and the other side was read completely |
| `moved` | the same identity now sits somewhere else |
| `type` | a different class in the same place (for example one estimator replaced by another) |
| `implementation` | the code is different (docstrings, comments and layout are ignored) |
| `constants` | a module-level constant it uses changed (here `SMOOTHING`) |
| `settings`, `docs`, `stage`, `role` | configuration, docstring, stage or role changed |
| `rewired` | its links changed: what it calls, what data it passes, which state it shares |
| `evidence` | the same link, now more or less certain |
| `unknown` | it could not be judged, with the reason (for example, one side could not be read) |

Every comparison also lists what it cannot tell (`diff.to_dict()['limits']`, and on the page).

## Functions, pipelines and libraries

### A scikit-learn pipeline, and a plain function

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

fab.blueprint(make_pipeline(StandardScaler(), Ridge())).to_html('pipeline.html')
fab.blueprint(my_model.smooth).to_html('function.html')    # a plain function and the helpers it calls
```

scikit-learn estimators show their structure, settings and fitted state (pipelines, column transformers, feature
unions, voting and stacking ensembles, searches). Code inside libraries is not read: an installed package is one
closed machine, unless you open it with `user_packages=`.

### A PyTorch model

PyTorch modules show their layers and, for your own modules, the wiring read from `forward`:

```python
# file: tiny_net.py
import torch
from torch import nn


class TinyNet(nn.Module):
    """Encode, then predict one value."""

    def __init__(self):
        super().__init__()
        self.encode = nn.Linear(8, 16)
        self.head = nn.Linear(16, 1)

    def forward(self, x):
        """Encode with a ReLU, then apply the head."""
        return self.head(torch.relu(self.encode(x)))
```

```python
# requires: torch
import tiny_net

fab.blueprint(tiny_net.TinyNet()).to_html('tiny_net.html')
```

### A nested or stacked custom model

Models made of other models are drawn as rooms inside rooms: your own classes with their methods read from source,
library models as closed machines inside them. A stored object counts as a part when it learns or predicts (it has
`fit`, `predict`, `transform` or `forward`).

```python
# file: stacking.py
"""Two base models blended by a hand-written combiner."""
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge


class WeightedBlender:
    """Blend the base predictions with weights learned by least squares."""

    def fit(self, predictions, y):
        """Learn one weight per base model."""
        self.weights_ = np.linalg.lstsq(np.column_stack(predictions), y, rcond=None)[0]
        return self

    def transform(self, predictions):
        """The weighted sum of the base models' predictions."""
        return np.column_stack(predictions) @ self.weights_


class Stack:
    """Fit every base model, then blend their predictions."""

    def __init__(self, models=None, blender=None):
        self.models = [Ridge(), RandomForestRegressor(n_estimators=20)] if models is None else models
        self.blender = WeightedBlender() if blender is None else blender

    def fit(self, X, y):
        """Fit each base model, then the blender on their predictions."""
        for m in self.models:
            m.fit(X, y)
        self.blender.fit([m.predict(X) for m in self.models], y)
        return self

    def predict(self, X):
        """Blend the base models' predictions."""
        return self.blender.transform([m.predict(X) for m in self.models])
```

```python
import stacking

stack = fab.blueprint(stacking.Stack())
stack.to_html('stack.html')
```

### Training only, inference only

A class with only `fit`, only `predict`, or a function on its own is drawn as it is (see
[Partial pipelines and scope](#partial-pipelines-and-scope)):

```python
# file: steps.py
import numpy as np


def clean(X):
    """Replace missing values with zeros."""
    return np.nan_to_num(X)


class Trainer:
    """Training only: learn a scale."""

    def fit(self, X, y):
        self.scale_ = float(np.std(clean(X))) or 1.0
        return self


def score(model, X):
    """Inference only: apply a trained model."""
    return clean(X) / model.scale_
```

```python
import steps

fab.blueprint(steps.Trainer()).to_html('training_only.html')
fab.blueprint(steps.score).to_html('inference_only.html')
```

### Affogato and Crepe

caramelab's own forecasting models are ordinary custom Python models to dessertfab: no adapter, nothing special.
Drawing them is a good way to see how a larger algorithm is put together:

```python
from caramelab.affogato import Affogato
from caramelab.crepe import Crepe

fab.blueprint(Affogato()).to_html('affogato.html')
fab.blueprint(Crepe()).to_html('crepe.html')
```

## Pages, files and notebooks

| Output | How |
|---|---|
| an interactive page | `bp.to_html('page.html')`: one self-contained file that works offline |
| the saved document | `bp.to_json('bp.json')` (contract 1.0); `fab.load('bp.json')` draws it again later, without the code |
| a text outline | `print(bp.summary())` |
| inline in a notebook | make `bp` (or a comparison, or a `Graph`) the last line of a cell; see [In a notebook](#in-a-notebook) |
| an image | dessertfab does not write images. Open the page in a browser and take a screenshot or print it to PDF; a headless browser can do the same in a script |

```python
again = fab.load('v1.json')
again.to_html('v1_again.html')
print(again.summary())
```

## Stored models and MLflow

`fab.blueprint` also takes a model where it is stored: an MLflow URI (`runs:/<run>/model`,
`models:/<name>/<version>`, `models:/<name>@<alias>`), a folder holding an MLflow model, or a `.pkl` / `.joblib`
file, locally or in cloud storage. Loading a stored model runs code stored with it, so it needs `trusted=True`;
without it nothing is downloaded or read. `fab.log_factory(bp)` saves a page, a text summary and the factory into
the active MLflow run.

```python
# requires: mlflow
import mlflow

mlflow.set_tracking_uri('sqlite:///mlflow.db')               # a local store; use your own tracking server
with mlflow.start_run():
    info = mlflow.sklearn.log_model(make_pipeline(StandardScaler(), Ridge()), name='model')
    fab.log_factory(fab.blueprint(make_pipeline(StandardScaler(), Ridge())))

stored = fab.blueprint(info.model_uri, trusted=True)        # only for models you trust
stored.to_html('stored.html')
```

MLflow support is limited to these: reading a stored model's structure, and saving pages to runs. dessertfab does
not read MLflow metrics or run histories.

## When automatic reading is not enough

Three ways to tell dessertfab what it cannot find on its own, from lightest to fullest.

### Naming parts yourself

Automatic keys are the default. To keep a part's identity across refactors, or to put it in a stage or block of
your choosing, label it:

```python
@fab.station(id='smoother', stage='transform', block='Feature prep')
def my_smoother(X):
    return X
```

You can also pass the same keys without touching the code: `fab.blueprint(model, labels={'smooth': {'id':
'smoother'}})`. `compare()` matches parts by identity first, so a labelled part that moves is reported as `moved`
instead of removed and added.

### Describing a pipeline by hand

For a pipeline that is not in Python objects (a workflow tool, a remote service, a design on a whiteboard), or to
show a plan before writing code, describe it with a `Graph`. No ML library is needed and nothing runs; every link is
`declared`.

```python
g = fab.Graph('churn model')
raw = g.input('customers', schema=['age', 'plan', 'spend'])
feats = g.step('features', role='encode', inputs=raw)
store = g.external('feature store', inputs=feats)
model = g.step('gbm', role='model', inputs=[store, g.input('labels', role='target')], settings={'n_estimators': 300})
g.output('scores', inputs=model)
g.to_html('churn.html')
```

### Teaching dessertfab a library

An adapter tells dessertfab what a library's objects are, what they contain, which settings they have and which of
them are data. Each capability is optional; an adapter must decide from the type alone, never by calling the
object. An adapter that fails is switched off for that type and reported on the page, and the rest still draws.

```python
# file: boosting.py
class Booster:
    """A library model that dessertfab knows nothing about."""

    def __init__(self, rounds=10):
        self.rounds = rounds
        self.trees = []
```

```python
import boosting
from caramelab.dessertfab import adapters


class BoostingAdapter(adapters.Adapter):
    name = 'boosting'
    capabilities = frozenset({'label', 'settings'})

    def matches(self, obj):
        return type(obj).__module__ == 'boosting'

    def label(self, obj):
        return {'role': 'model', 'family': 'tree_ensemble'}

    def settings(self, obj):
        return {'rounds': obj.rounds}


adapters.register(BoostingAdapter())
fab.blueprint(boosting.Booster()).to_html('booster.html')
adapters.unregister('boosting')
```

A library can ship its adapter in its own package and advertise it under the `caramelab.dessertfab.adapters` entry
point group. Installed adapters are never loaded on their own: call `adapters.discover(load=True)`.

## Options

| Option | What it does |
|---|---|
| `source=False` | do not read source code: objects and settings only |
| `docs=False` | leave docstrings out of the document |
| `user_packages='mypkg'` | read the source of an installed package as your own code |
| `trusted=True` | allow loading a stored model (an MLflow URI, a pickle or a cloud folder), which runs code stored with it |
| `to_json(contract=False)` | write the older internal format (`load()` reads both) |

## What it cannot tell you

- **Fingerprints compare syntax.** The same fingerprint means the same code, not proven identical behaviour.
- **State links are possible, not proven.** They show that one method writes an attribute another reads, not the
  order in which the methods run.
- **Some calls are listed, not followed:** calls through `getattr`, stored callables, inner functions, and methods
  of module-level objects. These appear as notes on the machine and in the coverage line.
- **Parts are objects that learn or predict.** A stored object is drawn as a part when it has `fit`, `predict`,
  `transform` or `forward`. A call into another object of your own stored on the model (`self.helper.run(x)`) is
  listed as not followed.
- **Local variables are not tracked.** In `for m in self.models: m.fit(X, y)`, dessertfab does not know which
  object `m` holds, so the call is not drawn; the models themselves are still drawn as parts.
- **Hooks make an object opaque.** An object whose class defines `__getattr__`, `__getattribute__` or a metaclass
  hook is drawn as one opaque box. Reading it could run its code, so dessertfab does not look inside. A setting
  that holds such an object (or such a class) is shown by its class name only.
- **Renames are not detected.** A renamed method is reported as one removed and one added.
- **Secrets are hidden by name, not found everywhere.** Settings, constants and keys whose names look like
  credentials (`API_KEY`, `password`, `accessToken`, `clientSecret`) are shown as `***`, and credentials inside URLs and `Bearer` headers are masked. A comparison
  then reports the part as `unknown`, because hidden values can't be shown to be equal. Docstrings, file paths and
  values stored under ordinary names are shown as they are: check a page before you share it, and use `docs=False` to
  leave docstrings out.
- **Only plain JSON is read.** `compare()` and `load()` take a blueprint, a `Graph`, a dict, JSON text or a path
  (`str` or `pathlib`). A dict must hold plain JSON values all the way down: text, numbers, `True`/`False`, `None`,
  lists and dicts with text keys. Anything else, subclasses included, is refused without being read. This keeps
  reading inert; it is not a sandbox for untrusted Python objects.
- **A `with` block or a `try` may skip calls.** Calls after the first statement of a `try` whose error is caught, or
  of a `with` whose manager may swallow errors, are `potential`. A few library managers (`open`,
  `warnings.catch_warnings`, `np.errstate`, `torch.no_grad` and similar) never swallow errors, so their calls stay
  certain. They count only when the name in your code is that very library object; a function of your own called
  `errstate` is not trusted. In such a block, even the first call is certain only when nothing before it can fail:
  in `self.missing(finish(x))`, looking up `self.missing` comes first, so `finish` is `potential`.

## In a notebook

A blueprint, a comparison and a `Graph` show themselves inline in Jupyter and IPython: make one the last line of a
cell, or pass it to `display()`. The page runs inside a sandboxed frame.

```
bp = fab.blueprint(model)
bp                                   # or display(bp); also fab.compare(a, b) and a Graph
```

Code written in notebook cells is read from the text the notebook keeps for each cell. Functions, classes and their
methods are read as if they were in a file, and their source location shows as `<cell>`. Keys use the name, not the
cell, so running a cell again and comparing keeps every part's identity. Code with no source anywhere (made with
`exec`, or in a session that keeps no text) is drawn as an opaque box, and calls into it are listed as not followed:
the coverage line never says such code was read.

This was tested with IPython. Other notebook front ends that keep cell text the same way should work, but have not
been tested. Where a front end does not show inline HTML, write the page with `bp.to_html('page.html')`, or pass
`bp.to_html()` to the front end's own HTML display function.

## A blueprint is not a run

A blueprint shows structure: what the code can do, read from the objects and the source. It does not show what
happened when the code ran. A `potential` link may never be taken; an `inferred` link is taken on every path that
completes, but the data that flowed through it, its shape and its timing are not known; state links say that one
method writes what another reads, not that they ran in that order. To see an actual run, the experimental recorder
(`dessertfab.experimental.record`) watches one and draws what was observed; it is slower than the run itself and
its results may still be wrong in places.

## Partial pipelines and scope

You don't need a full training-and-inference model. A class with only `fit`, only `predict`, a method with any
other name, or a single function (feature step, objective, post-processing) is drawn as it is:

- **"No stage" is a valid answer.** Stages come from method names (`fit`, `predict`, `transform`, ...) and from your
  own labels. A function called `assemble` has no stage until you give it one with `fab.station(stage=...)`; nothing
  is guessed.
- **A blueprint covers what you pass to it.** `fab.blueprint(my_model.smooth)` reads `smooth` and the helpers it
  calls, not the rest of the file. A helper that is not in the picture may still exist in your code.
- **Compare like with like.** Comparing a function's blueprint with a whole model's reports the model's other parts
  as `added`: they are new to the picture, not necessarily new to the code. Parts present in both keep their keys, so
  their real changes still show. To see what an edit changed, compare blueprints of the same object before and after.

