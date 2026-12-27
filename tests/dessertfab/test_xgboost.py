"""XGBoost through its adapter: scikit-learn-style models in a pipeline and the native training API."""


import warnings

import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from caramelab import dessertfab as fab

xgb = pytest.importorskip('xgboost')
rng = np.random.default_rng(2)


X = rng.normal(size=(80, 4))
y = X @ [1.0, -1.0, 0.5, 2.0] + rng.normal(scale=0.1, size=80)


@pytest.mark.recording
def test_sklearn_style_model_in_a_pipeline():
    pipe = Pipeline([('scale', StandardScaler()), ('gbm', xgb.XGBRegressor(n_estimators=5, max_depth=3))]).fit(X, y)
    F = fab.blueprint(pipe)
    gbm = F.station('gbm')
    assert (gbm.role, gbm.family, gbm.recognized_by) == ('model', 'tree_ensemble', 'library:xgboost')
    assert gbm.params['n_estimators'] == 5 and gbm.params['max_depth'] == 3 and gbm.params['n_trees'] == 5
    assert 'n_estimators' in gbm.changed and 'max_depth' in gbm.changed
    assert F.meta['adapters']['used'] == ['sklearn', 'xgboost'] and F.meta['adapters']['errors'] == []
    plain = pipe.predict(X)
    with fab.experimental.record() as rec:
        traced = pipe.predict(X)
    np.testing.assert_array_equal(plain, traced)
    assert rec.factory.station('gbm').calls['predict']['count'] == 1


@pytest.mark.recording
def test_native_training_api():
    params = {'max_depth': 3, 'eta': 0.2, 'objective': 'reg:squarederror'}

    def run():
        dtrain = xgb.DMatrix(X, label=y)
        booster = xgb.train(params, dtrain, num_boost_round=4)
        return booster.predict(xgb.DMatrix(X))

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        plain = run()
        with fab.experimental.record() as rec:
            traced = run()
    np.testing.assert_array_equal(plain, traced)
    F = rec.factory
    train = F.station('train')
    assert (train.role, train.recognized_by) == ('model', 'library:xgboost')
    booster = F.find('Booster')[0]
    assert booster.role == 'model' and booster.params['max_depth'] == 3 and booster.params['n_trees'] == 4
    labels = {(F.station_by_id(b.src).name, F.station_by_id(b.dst).name): b.label for b in F.belts}
    assert any(dst == 'train' and lab.startswith('DMatrix (80, 4)') for (_, dst), lab in labels.items())
    assert not F.find('__init__')                              # DMatrix's wrapped constructor is not a step


@pytest.mark.recording
def test_data_passed_through_a_wrapper_is_not_drawn_twice():
    # xgboost's inner_f wrapper passes *args: the tuple must not become a second dock for X, and the DMatrix is traced
    # back to the user's X and y.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fab.experimental.record() as rec:
            xgb.train({'max_depth': 2}, xgb.DMatrix(X, label=y), num_boost_round=2)
    assert sorted(s.name for s in rec.factory.stations if s.kind == 'input') == ['X', 'y']


@pytest.mark.recording
def test_a_dock_is_not_named_after_a_library_variable():
    # Booster.predict is called through xgboost's inner_f, whose loop variable 'arg' holds the DMatrix. The call is
    # read past the wrapper, so the dock is named after the user's own variable inside DMatrix(X).
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        b = xgb.train({'max_depth': 2}, xgb.DMatrix(X, label=y), num_boost_round=2)
        with fab.experimental.record() as rec:
            b.predict(xgb.DMatrix(X))
    assert [s.name for s in rec.factory.stations if s.role == 'input'] == ['X']       # 'results' is the output


def test_booster_settings_without_running_it():
    booster = xgb.train({'max_depth': 2, 'eta': 0.5}, xgb.DMatrix(X, label=y), num_boost_round=3)
    s = fab.blueprint(booster).stations[0]
    assert (s.role, s.family) == ('model', 'tree_ensemble')
    assert s.params['max_depth'] == 2 and s.params['learning_rate'] == 0.5 and s.params['n_trees'] == 3
    assert s.params['n_features'] == 4 and s.params['objective'] == 'reg:squarederror'


@pytest.mark.recording
def test_native_train_hands_its_booster_to_predict():
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with fab.experimental.record() as rec:
            b = xgb.train({'max_depth': 2}, xgb.DMatrix(X, label=y), num_boost_round=2)
            b.predict(xgb.DMatrix(X))
    F = rec.factory
    n = {s.id: s.name for s in F.stations}
    belts = {(n[b.src], n[b.dst]): b for b in F.belts}
    assert ('train', 'Booster') in belts                       # the model train made is the one that predicts
    assert belts[('train', 'Booster')].found_by == 'return'
    assert belts.get(('X', 'Booster')) is not None             # predict's DMatrix is built from the user's X
    assert sorted(s.name for s in F.stations if s.role == 'input') == ['X', 'y']
