"""Pipelines wired in different ways (scikit-learn compositions, searches, ensembles, tables and hand-written loops),
each with the roles a reader would expect. Each case's ``run`` returns its predictions, so tests can check that
recording never changes them."""
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_transformer
from sklearn.datasets import make_classification, make_regression
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingRegressor,
    VotingClassifier,
)
from sklearn.feature_selection import SelectFromModel, SelectKBest, VarianceThreshold, f_regression
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import FeatureUnion, Pipeline, make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, PolynomialFeatures, QuantileTransformer, RobustScaler, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

Xc, yc = make_classification(n_samples=300, n_features=8, n_informative=5, random_state=0)
Xr, yr = make_regression(n_samples=300, n_features=8, noise=5.0, random_state=0)


def _mixed_frame():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({'age': rng.normal(40, 10, 300), 'income': rng.normal(50, 15, 300),
                       'city': rng.choice(['a', 'b', 'c'], 300), 'plan': rng.choice(['x', 'y'], 300)})
    df.loc[rng.choice(300, 20, replace=False), 'income'] = np.nan
    y = (df.age.fillna(40) + rng.normal(0, 5, 300) > 42).astype(int).to_numpy()
    return df, y


# ---------------------------------------------------------------- 1. scikit-learn Pipeline
def run_pipeline():
    model = Pipeline([('scaler', StandardScaler()), ('pca', PCA(n_components=3)), ('clf', LogisticRegression(C=0.5))])
    model.fit(Xc, yc)
    return model.predict_proba(Xc)


# ---------------------------------------------------------------- 2. ColumnTransformer with a nested Pipeline
def run_column_transformer():
    df, y = _mixed_frame()
    num = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    prep = ColumnTransformer([('num', num, ['age', 'income']), ('cat', OneHotEncoder(handle_unknown='ignore'), ['city', 'plan'])])
    model = Pipeline([('prep', prep), ('forest', RandomForestClassifier(n_estimators=20, random_state=0))])
    model.fit(df, y)
    return model.predict_proba(df)


# ---------------------------------------------------------------- 3. FeatureUnion
def run_feature_union():
    feats = FeatureUnion([('pca', PCA(n_components=2)), ('kbest', SelectKBest(f_regression, k=3))])
    model = Pipeline([('features', feats), ('ridge', Ridge(alpha=2.0))])
    model.fit(Xr, yr)
    return model.predict(Xr)


# ---------------------------------------------------------------- 4. StackingRegressor
def run_stacking():
    model = StackingRegressor([('ridge', Ridge()), ('knn', KNeighborsRegressor()),
                               ('tree', DecisionTreeRegressor(max_depth=4, random_state=0))],
                              final_estimator=LinearRegression(), cv=3)
    model.fit(Xr, yr)
    return model.predict(Xr)


# ---------------------------------------------------------------- 5. grid search, split and metric functions
def run_grid_search():
    X_train, X_test, y_train, y_test = train_test_split(Xc, yc, test_size=0.25, random_state=0)
    search = GridSearchCV(Pipeline([('scale', StandardScaler()), ('svc', SVC())]), {'svc__C': [0.1, 1.0, 10.0]}, cv=3)
    search.fit(X_train, y_train)
    pred = search.predict(X_test)
    accuracy_score(y_test, pred)
    return pred


# ---------------------------------------------------------------- 6. plain functions, no classes
def load_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 3))
    X[rng.choice(200, 10, replace=False), 1] = np.nan
    y = X[:, 0] * 2 - np.nan_to_num(X[:, 1]) + rng.normal(0, .1, 200)
    return X, y


def fill_missing(X):
    col_means = np.nanmean(X, axis=0)
    return np.where(np.isnan(X), col_means, X)


def add_features(X):
    return np.column_stack([X, X[:, 0] * X[:, 2], np.ones(len(X))])


def fit_linear(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return coef


def predict_linear(coef, X):
    return X @ coef


def rmse(y, y_hat):
    return float(np.sqrt(np.mean((y - y_hat) ** 2)))


def run_plain_functions():
    X, y = load_data()
    X = add_features(fill_missing(X))
    coef = fit_linear(X, y)
    pred = predict_linear(coef, X)
    rmse(y, pred)
    return pred


# ---------------------------------------------------------------- 7. hand-wired stacking with functions
def train_models(X, y):
    return [Ridge(alpha=1.0).fit(X, y), GradientBoostingRegressor(n_estimators=30, random_state=0).fit(X, y)]


def blend_predictions(models, X, weights):
    return sum(w * m.predict(X) for m, w in zip(models, weights))


def run_hand_stacking():
    models = train_models(Xr, yr)
    pred = blend_predictions(models, Xr, (0.7, 0.3))
    mean_absolute_error(yr, pred)
    return pred


# ---------------------------------------------------------------- 8. custom classes, not scikit-learn
class Standardize:
    def __init__(self, with_mean=True):
        self.with_mean = with_mean

    def fit(self, X, y=None):
        self.mu_ = X.mean(0) if self.with_mean else 0.0
        self.sd_ = X.std(0)
        return self

    def transform(self, X):
        return (X - self.mu_) / self.sd_


class WeightedBlender:
    def __init__(self, models, weights=None):
        self.models = models
        self.weights = weights

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict(self, X):
        w = self.weights or [1 / len(self.models)] * len(self.models)
        return sum(wi * m.predict(X) for wi, m in zip(w, self.models))


def run_custom_classes():
    scaler = Standardize().fit(Xr)
    Z = scaler.transform(Xr)
    blender = WeightedBlender([LinearRegression(), KNeighborsRegressor(n_neighbors=7)], weights=[0.6, 0.4]).fit(Z, yr)
    return blender.predict(Z)


# ---------------------------------------------------------------- the zoo and its expected roles
CASES = {
    'pipeline': (run_pipeline, 'sklearn', {'Pipeline': 'pipeline', 'scaler': 'scale', 'pca': 'reduce', 'clf': 'model'}),
    'column_transformer': (run_column_transformer, 'sklearn', {
        'Pipeline': 'pipeline', 'prep': 'route', 'num': 'pipeline', 'impute': 'impute', 'scale': 'scale', 'cat': 'encode',
        'forest': 'model'}),
    'feature_union': (run_feature_union, 'sklearn', {
        'Pipeline': 'pipeline', 'features': 'union', 'pca': 'reduce', 'kbest': 'select', 'ridge': 'model'}),
    'stacking': (run_stacking, 'sklearn', {
        'StackingRegressor': 'combine', 'ridge': 'model', 'knn': 'model', 'tree': 'model', 'final_estimator': 'model'}),
    'grid_search': (run_grid_search, 'sklearn', {
        'GridSearchCV': 'search', 'best_estimator': 'pipeline', 'scale': 'scale', 'svc': 'model',
        'train_test_split': 'split', 'accuracy_score': 'metric'}),
    'plain_functions': (run_plain_functions, 'hand', {
        'load_data': 'input', 'fill_missing': 'impute', 'add_features': 'feature', 'fit_linear': 'model',
        'predict_linear': 'model', 'rmse': 'metric'}),
    'hand_stacking': (run_hand_stacking, 'hand', {
        'train_models': 'model', 'Ridge': 'model', 'GradientBoostingRegressor': 'model', 'blend_predictions': 'combine',
        'mean_absolute_error': 'metric'}),
    'custom_classes': (run_custom_classes, 'hand', {
        'Standardize': 'scale', 'WeightedBlender': 'combine', 'models[0]': 'model', 'models[1]': 'model'}),
}


# ---------------------------------------------------------------- more wiring: ensembles, searches, hand-made loops
def run_voting_calibrated():
    vote = VotingClassifier([('lr', LogisticRegression(max_iter=500)), ('nb', GaussianNB())], voting='soft')
    cal = CalibratedClassifierCV(vote, cv=3)
    cal.fit(Xc, yc)
    return cal.predict_proba(Xc)


def run_make_pipeline_random_search():
    pipe = make_pipeline(KNNImputer(), VarianceThreshold(), MinMaxScaler(), HistGradientBoostingClassifier(max_iter=20))
    search = RandomizedSearchCV(pipe, {'histgradientboostingclassifier__max_depth': [2, 3, 4]}, n_iter=2, cv=2,
                                random_state=0)
    search.fit(Xc, yc)
    return f1_score(yc, search.predict(Xc))


def run_target_transform():
    model = TransformedTargetRegressor(regressor=make_pipeline(PolynomialFeatures(2), Ridge()),
                                       transformer=QuantileTransformer(n_quantiles=50))
    model.fit(Xr, yr)
    return model.predict(Xr)


def clean_rows(X):
    return np.nan_to_num(X)


def scale_columns(X):
    return (X - X.mean(0)) / X.std(0)


def kfold_scores(X, y):
    scores = []
    for tr, te in KFold(3).split(X):
        m = Ridge().fit(X[tr], y[tr])
        scores.append(np.mean((m.predict(X[te]) - y[te]) ** 2))
    return scores


class AverageEnsemble:
    def __init__(self, members):
        self.members = members

    def fit(self, X, y):
        for m in self.members:
            m.fit(X, y)
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)


class ClipOutput:
    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi

    def __call__(self, p):
        return np.clip(p, self.lo, self.hi)


def run_hand_loop():
    X = scale_columns(clean_rows(Xr))
    kfold_scores(X, yr)
    ens = AverageEnsemble([Ridge(alpha=1.0), Ridge(alpha=10.0)]).fit(X, yr)
    return ClipOutput(-100, 100)(ens.predict(X))


WIRED = {
    'voting_calibrated': (run_voting_calibrated, 'sklearn',
                          {'CalibratedClassifierCV': 'calibrate', 'VotingClassifier': 'combine',
                           'lr': 'model', 'nb': 'model'}),
    'make_pipeline_random_search': (run_make_pipeline_random_search, 'sklearn',
                                    {'RandomizedSearchCV': 'search', 'knnimputer': 'impute',
                                     'variancethreshold': 'select', 'minmaxscaler': 'scale',
                                     'histgradientboostingclassifier': 'model', 'f1_score': 'metric'}),
    'target_transform': (run_target_transform, 'sklearn',
                         {'TransformedTargetRegressor': 'model', 'polynomialfeatures': 'feature', 'ridge': 'model',
                          'transformer': 'scale'}),
    'hand_loop': (run_hand_loop, 'hand',
                  {'clean_rows': 'impute', 'scale_columns': 'scale', 'kfold_scores': 'metric',
                   'AverageEnsemble': 'combine', 'ClipOutput': 'postprocess'}),
}


# ---------------------------------------------------------------- tables, column transformers, multi-output
rng = np.random.default_rng(1)
table = pd.DataFrame({'size': rng.normal(size=200), 'weight': rng.normal(size=200),
                      'colour': rng.choice(['red', 'blue', 'green'], 200)})
table.loc[::9, 'size'] = np.nan
target = rng.normal(size=200)


def run_bagging_cv():
    bag = BaggingClassifier(DecisionTreeClassifier(max_depth=3), n_estimators=5, random_state=0)
    return cross_val_score(bag, Xc, yc, cv=3).mean()


def run_select_from_model():
    prep = make_column_transformer((make_pipeline(SimpleImputer(), RobustScaler()), ['size', 'weight']),
                                   (OneHotEncoder(), ['colour']))
    pipe = make_pipeline(prep, SelectFromModel(Lasso(alpha=0.01)), AdaBoostRegressor(n_estimators=10, random_state=0))
    pipe.fit(table, target)
    return pipe.predict(table)


def run_multioutput_cluster():
    Y = np.c_[yr, -yr]
    multi = MultiOutputRegressor(Ridge()).fit(Xr, Y)
    groups = KMeans(n_clusters=3, n_init=3, random_state=0).fit_predict(Xr)
    return multi.predict(Xr), groups


class GradientDescentRegressor:
    def __init__(self, lr=0.01, epochs=50):
        self.lr, self.epochs = lr, epochs

    def fit(self, X, y):
        self.w = np.zeros(X.shape[1])
        for _ in range(self.epochs):
            self.w -= self.lr * X.T @ (X @ self.w - y) / len(y)
        return self

    def predict(self, X):
        return X @ self.w


class Bucketizer:
    def __init__(self, bins=4):
        self.bins = bins

    def fit(self, X, y=None):
        self.edges = np.quantile(X, np.linspace(0, 1, self.bins + 1)[1:-1], axis=0)
        return self

    def transform(self, X):
        return np.stack([np.searchsorted(self.edges[:, j], X[:, j]) for j in range(X.shape[1])], axis=1)


def holdout_rows(X, y, share=0.25):
    n = int(len(y) * (1 - share))
    return X[:n], X[n:], y[:n], y[n:]


def evaluate_model(model, X, y):
    return float(np.mean(np.abs(model.predict(X) - y)))


def run_handmade():
    X_tr, X_te, y_tr, y_te = holdout_rows(Xr, yr)
    codes = Bucketizer().fit(X_tr)
    models = {'gd': GradientDescentRegressor().fit(codes.transform(X_tr), y_tr)}
    return evaluate_model(models['gd'], codes.transform(X_te), y_te)


TABULAR = {
    'bagging_cv': (run_bagging_cv, 'sklearn',
                   {'BaggingClassifier': 'model', 'DecisionTreeClassifier': 'model', 'cross_val_score': 'metric'}),
    'select_from_model': (run_select_from_model, 'sklearn',
                          {'Pipeline': 'pipeline', 'columntransformer': 'route', 'simpleimputer': 'impute',
                           'robustscaler': 'scale', 'onehotencoder': 'encode', 'selectfrommodel': 'select',
                           'adaboostregressor': 'model'}),
    'multioutput_cluster': (run_multioutput_cluster, 'sklearn',
                            {'MultiOutputRegressor': 'model', 'Ridge': 'model', 'KMeans': 'model'}),
    'handmade': (run_handmade, 'hand',
                 {'holdout_rows': 'split', 'Bucketizer': 'encode', 'GradientDescentRegressor': 'model',
                  'evaluate_model': 'metric'}),
}


CASES = {**CASES, **WIRED, **TABULAR}
