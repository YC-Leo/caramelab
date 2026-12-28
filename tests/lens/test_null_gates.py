"""Null gates: candidate restoration and the context finder must not over-read chance or re-weighting."""

import warnings

import numpy as np
import pandas as pd

from caramelab import lens

OFF = dict(sensitivity=None, representation=None)


def _restoration(d, cand):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = lens.audit(d, target="y", task="regression", candidate_features=cand, modules=["candidates"], **OFF)
    return next(f for f in r.findings if f.engine == "candidate_information" and f.code == "restoration")


def _frame(seed, n=1800):
    g = np.random.default_rng(seed)
    X = g.normal(size=(n, 4))
    return g, X, pd.DataFrame(X, columns=["x0", "x1", "x2", "x3"])


def test_null_candidate_does_not_restore():
    g, X, d = _frame(1)
    d["y"] = X[:, 0] + 0.5 * g.normal(size=len(d))
    f = _restoration(d, pd.DataFrame({"noise": g.integers(0, 2, len(d))}, index=d.index))
    assert f.metrics["restores_beyond_null"] is False and f.status == "inconclusive"


def test_true_context_restores_beyond_its_null():
    g, X, d = _frame(2)
    h = g.integers(0, 2, len(d))
    d["y"] = X[:, 0] + 6 * h + 0.1 * g.normal(size=len(d))
    f = _restoration(d, pd.DataFrame({"hidden": h}, index=d.index))
    assert f.metrics["restores_beyond_null"] and f.status == "descriptive"
    assert f.metrics["heldout_gain"] > f.metrics["heldout_null_q95"]


def test_copy_of_a_visible_feature_is_reweighting_not_restoration():
    g, X, d = _frame(3)
    d["y"] = X[:, 0] + 3 * X[:, 1] + 0.3 * g.normal(size=len(d))
    f = _restoration(d, pd.DataFrame({"copy_x1": X[:, 1]}, index=d.index))
    assert f.metrics["redundant_with_visible"] and f.status == "inconclusive"


def _contexts(truth, seed):
    g = np.random.default_rng(seed)
    n = 2400
    grp = g.integers(0, 2, n)
    hidden = g.choice([-1, 1], n)
    exposed = grp if truth == "structured" else g.integers(0, 2, n)
    d = pd.DataFrame({"price": g.normal(size=n), "market": np.where(grp, "B", "A"), "noise": g.normal(size=n)})
    d["y"] = d.price + 6 * exposed * hidden + g.normal(scale=0.1, size=n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = lens.audit(d, target="y", task="regression", modules=["ambiguity"], sensitivity=None)
    return r.tables["ambiguity_contexts"].set_index("channel")


def test_structured_context_replicates_with_a_large_effect():
    t = _contexts("structured", 90)
    assert t.loc["reference_ambiguity", "context"] == "market"
    assert t.loc["reference_ambiguity", "replication"] == "replicated, large"


def test_null_context_ranking_is_not_reported_as_a_large_replication():
    t = _contexts("null", 91)
    assert (t.replication != "replicated, large").all()
