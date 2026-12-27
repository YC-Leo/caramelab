"""Models stored elsewhere: MLflow (tracking server, registry, any artifact store) and plain files in cloud storage.

MLflow and fsspec are optional: they are imported only when a stored model is asked for.
"""
from __future__ import annotations

import os
import re

_MLFLOW_SCHEMES = ('runs:/', 'models:/', 'dbfs:/', 'mlflow-artifacts:/')
_URL = re.compile(r'^[a-z][a-z0-9+.-]*://', re.I)
_PICKLE_SUFFIXES = ('.pkl', '.pickle', '.joblib')


def is_mlflow_model(obj) -> bool:
    """A model loaded with ``mlflow.pyfunc.load_model``."""
    return type(obj).__module__.startswith('mlflow.') and type(obj).__name__ == 'PyFuncModel'


def is_stored(source) -> bool:
    """A string or path that names a stored model rather than an object in memory."""
    return isinstance(source, (str, os.PathLike))


def _need(module: str, extra: str):
    try:
        return __import__(module)
    except ImportError as e:
        raise ImportError(f'{module} is needed to read this model: pip install "caramelab[{extra}]"') from e


def _is_mlflow_location(s: str) -> bool:
    if s.startswith(_MLFLOW_SCHEMES):
        return True
    if s.lower().endswith(_PICKLE_SUFFIXES):
        return False
    if _URL.match(s) and not s.startswith('file://'):
        return True                                   # s3://, gs://, abfss://, https:// ... an MLflow model folder
    path = s[len('file://'):] if s.startswith('file://') else s
    return os.path.isfile(os.path.join(path, 'MLmodel'))


def unwrap_mlflow(model) -> tuple[object, dict]:
    """(the underlying model, details) for a loaded MLflow pyfunc model."""
    meta = {}
    info = getattr(model, 'metadata', None)
    if info is not None:
        meta.update(_mlflow_meta(info))
    impl = getattr(model, 'get_raw_model', None)
    if impl is not None:
        try:
            return impl(), meta
        except NotImplementedError:
            pass
    unwrap = getattr(model, 'unwrap_python_model', None)
    if unwrap is not None:
        try:
            return unwrap(), meta
        except Exception:
            pass
    return getattr(model, '_model_impl', model), meta


def _mlflow_meta(info) -> dict:
    meta = dict(flavors=sorted(info.flavors), run_id=info.run_id, model_uuid=getattr(info, 'model_uuid', None),
                mlflow_version=getattr(info, 'mlflow_version', None))
    sig = getattr(info, 'signature', None)
    if sig is not None:
        meta['signature'] = dict(inputs=str(sig.inputs), outputs=str(sig.outputs) if sig.outputs else None)
    return {k: v for k, v in meta.items() if v is not None}


def load_mlflow(uri: str, *, trusted: bool = False) -> tuple[object, dict]:
    """(model object, details) for an MLflow model URI, a cloud folder holding an MLflow model, or a local one.

    MLflow's loaders unpickle most models, which runs code stored with the model, so only load models you trust, and say
    so with ``trusted=True``. Nothing is downloaded or read before that.
    """
    if not trusted:
        raise PermissionError(f'loading the MLflow model {uri!r} runs code stored with it; pass trusted=True for models '
                              'you trust, or load it yourself with mlflow.pyfunc.load_model and pass the loaded model')
    _need('mlflow', 'mlflow')
    import mlflow.models
    import mlflow.pyfunc
    info = mlflow.models.Model.load(uri)
    meta = dict(source='mlflow', uri=uri, **_mlflow_meta(info))
    m = re.match(r'^models:/([^/@]+)(?:/(\w+)|@(\w+))?$', uri)
    if m and not m.group(1).startswith('m-'):
        meta['registered_model'] = m.group(1)
        if m.group(2):
            meta['version' if m.group(2).isdigit() else 'stage'] = m.group(2)
        if m.group(3):
            meta['alias'] = m.group(3)
    if 'sklearn' in info.flavors:                     # the native flavor gives back the estimator itself
        import mlflow.sklearn
        return mlflow.sklearn.load_model(uri), meta
    obj, more = unwrap_mlflow(mlflow.pyfunc.load_model(uri))
    return obj, {**more, **meta}


def load_artifact(uri: str | os.PathLike, *, trusted: bool = False, storage_options: dict | None = None):
    """Load a pickled or joblib model from a local path or cloud storage (``s3://``, ``gs://``, ``abfss://``...).

    Unpickling runs code stored in the file, so only load files you trust, and say so with ``trusted=True``.
    Cloud paths need ``fsspec`` and the provider's package (``s3fs``, ``gcsfs`` or ``adlfs``); credentials come from the
    usual environment or from ``storage_options``.
    """
    uri = os.fspath(uri)
    if not trusted:
        raise PermissionError('loading a pickle runs code stored in the file; pass trusted=True for files you trust')
    fsspec = _need('fsspec', 'cloud')
    with fsspec.open(uri, 'rb', **(storage_options or {})) as f:
        if uri.lower().endswith('.joblib'):
            import joblib
            return joblib.load(f)
        import pickle
        return pickle.load(f)                         # noqa: S301 - the caller has said the file is trusted


def resolve(source, *, trusted: bool = False, storage_options: dict | None = None) -> tuple[object, dict]:
    """(model object, details about where it came from) for an object, a loaded MLflow model or a stored location."""
    if is_mlflow_model(source):
        obj, meta = unwrap_mlflow(source)
        return obj, dict(source='mlflow', **meta)
    if not is_stored(source):
        return source, {}
    s = os.fspath(source)
    if _is_mlflow_location(s):
        return load_mlflow(s, trusted=trusted)
    return load_artifact(s, trusted=trusted, storage_options=storage_options), dict(source='file', uri=s)


def log_factory(factory, artifact_path: str = 'dessertfab', *, run_id: str | None = None) -> str:
    """Save a factory into an MLflow run: ``factory.json`` (the full map), ``factory.html`` (the animated page) and
    ``summary.txt`` (readable outline).

    Uses the active run, or ``run_id``. Returns the artifact path of the JSON file.
    """
    mlflow = _need('mlflow', 'mlflow')
    path = f'{artifact_path.rstrip("/")}/factory.json'
    if run_id is None and mlflow.active_run() is None:
        raise RuntimeError('no active MLflow run: call inside mlflow.start_run() or pass run_id')
    mlflow.log_dict(factory.to_dict(), path, run_id=run_id)
    mlflow.log_text(factory.summary(), f'{artifact_path.rstrip("/")}/summary.txt', run_id=run_id)
    mlflow.log_text(factory.to_html(), f'{artifact_path.rstrip("/")}/factory.html', run_id=run_id)
    return path
