"""Stored models: MLflow (a local tracking store stands in for a server), pickles and joblib files read through
fsspec, only when loading is trusted."""


import pickle
import warnings

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import caramelab.dessertfab as fab

X = np.random.default_rng(0).normal(size=(60, 3))
y = X @ np.array([1.0, 2.0, 3.0])


def _pipe():
    return make_pipeline(StandardScaler(), Ridge(alpha=2.0)).fit(X, y)


@pytest.fixture
def mlflow_store(tmp_path, monkeypatch):
    mlflow = pytest.importorskip('mlflow')
    monkeypatch.setenv('MLFLOW_DISABLE_AGENT_HINT', '1')
    mlflow.set_tracking_uri(f'sqlite:///{tmp_path}/mlflow.db')
    mlflow.set_registry_uri(f'sqlite:///{tmp_path}/mlflow.db')
    mlflow.set_experiment(experiment_id=mlflow.create_experiment('dessertfab', artifact_location=(tmp_path / 'a').as_uri()))
    yield mlflow
    mlflow.set_tracking_uri(None)


def test_pickle_needs_trust_and_reads_through_fsspec():
    fsspec = pytest.importorskip('fsspec')
    with fsspec.open('memory://models/pipe.pkl', 'wb') as f:
        pickle.dump(_pipe(), f)
    with pytest.raises(PermissionError):
        fab.blueprint('memory://models/pipe.pkl')
    F = fab.blueprint('memory://models/pipe.pkl', trusted=True)
    assert [s.role for s in F.stations] == ['pipeline', 'scale', 'model']
    assert F.meta['origin'] == {'source': 'file', 'uri': 'memory://models/pipe.pkl'}


def test_joblib_file(tmp_path):
    joblib = pytest.importorskip('joblib')
    pytest.importorskip('fsspec')
    path = tmp_path / 'pipe.joblib'
    joblib.dump(_pipe(), path)
    assert [s.name for s in fab.blueprint(path, trusted=True).stations] == ['Pipeline', 'standardscaler', 'ridge']


def test_mlflow_uris(mlflow_store):  # noqa: ARG001
    import mlflow.sklearn
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with mlflow.start_run() as run:
            info = mlflow.sklearn.log_model(_pipe(), name='model', input_example=X[:2])
        mlflow.register_model(info.model_uri, 'demo')
        # Loading a model from an MLflow URI runs code stored with it, so it needs trusted=True.
        for uri in (info.model_uri, 'models:/demo/1', f'runs:/{run.info.run_id}/model'):
            with pytest.raises(PermissionError, match='trusted=True'):
                fab.blueprint(uri)
            F = fab.blueprint(uri, trusted=True)
            assert [s.role for s in F.stations] == ['pipeline', 'scale', 'model'], uri
            assert F.station('ridge').params['alpha'] == 2.0
            o = F.meta['origin']
            assert o['source'] == 'mlflow' and o['run_id'] == run.info.run_id and 'sklearn' in o['flavors']
            assert 'signature' in o
        assert fab.blueprint('models:/demo/1', trusted=True).meta['origin']['registered_model'] == 'demo'


@pytest.mark.recording
def test_custom_pyfunc_and_tracing_through_mlflow(mlflow_store):  # noqa: ARG001
    import mlflow.pyfunc

    class Serving(mlflow.pyfunc.PythonModel):
        def __init__(self, model):
            self.model = model

        def predict(self, context, model_input, params=None):
            return self.model.predict(model_input)

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with mlflow.start_run():
            info = mlflow.pyfunc.log_model(name='served', python_model=Serving(_pipe()))
        loaded = mlflow.pyfunc.load_model(info.model_uri)
        F = fab.blueprint(loaded)
        assert [(s.name, s.role) for s in F.stations][:3] == [('Serving', 'pipeline'), ('model', 'pipeline'),
                                                             ('standardscaler', 'scale')]
        plain = loaded.predict(X)
        with fab.experimental.record() as rec:
            traced = loaded.predict(X)
    np.testing.assert_array_equal(plain, traced)
    names = [s.name for s in rec.factory.stations]
    assert 'standardscaler' in names and 'ridge' in names
    assert not any(s.qualname.startswith('mlflow.') for s in rec.factory.stations)


def test_log_factory(mlflow_store, tmp_path):
    mlflow = mlflow_store
    F = fab.blueprint(_pipe())
    with pytest.raises(RuntimeError):
        fab.log_factory(F)
    with mlflow.start_run() as run:
        path = fab.log_factory(F)
    back = mlflow.artifacts.load_dict(f'runs:/{run.info.run_id}/{path}')
    assert back['format'] == F.to_dict()['format'] and len(back['stations']) == 3
    assert 'ridge' in mlflow.artifacts.load_text(f'runs:/{run.info.run_id}/dessertfab/summary.txt')
    assert '<canvas id="c">' in mlflow.artifacts.load_text(f'runs:/{run.info.run_id}/dessertfab/factory.html')


def test_untrusted_mlflow_uri_reads_nothing(monkeypatch):
    """Without trusted=True an MLflow location is refused before MLflow is imported or anything is downloaded."""
    import builtins
    real = builtins.__import__

    def no_mlflow(name, *a, **k):
        if name.startswith('mlflow'):
            raise AssertionError(f'imported {name} before the trust check')
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, '__import__', no_mlflow)
    for uri in ('runs:/abc/model', 'models:/demo/1', 'models:/demo@prod', 's3://bucket/model/MLmodel'):
        with pytest.raises(PermissionError, match='trusted=True'):
            fab.blueprint(uri)
