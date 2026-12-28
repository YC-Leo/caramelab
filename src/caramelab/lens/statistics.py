"""Descriptive statistical effect sizes and target-blind contrast kernels."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from scipy.spatial.distance import cdist


def frac(s):
    return float(np.mean(s)) if len(s) else None


def safe_corr(x, y):
    return (
        float(spearmanr(x, y).statistic) if len(x) >= 30 and len(np.unique(x)) > 1 and (len(np.unique(y)) > 1) else None
    )


def eta(x, g):
    if len(x) < 30 or np.var(x) == 0 or len(np.unique(g)) < 2:
        return None
    return float(
        sum((len(x[g == v]) * (x[g == v].mean() - x.mean()) ** 2 for v in np.unique(g))) / (len(x) * np.var(x))
    )


def tv(a, b):
    a = pd.Series(a).value_counts(normalize=True)
    b = pd.Series(b).value_counts(normalize=True)
    return float(a.subtract(b, fill_value=0).abs().sum() / 2)


def loss(y, q, j, task, scale):
    return (y[q, None] != y[j]).astype(float) if task == "classification" else 0.5 * ((y[q, None] - y[j]) / scale) ** 2


def partial(dy, dx, dz):
    a, b, c = [rankdata(v, axis=1) - (v.shape[1] + 1) / 2 for v in [dy, dz, dx]]
    den = (c * c).sum()
    if den > 1e-10:
        a -= c * (a * c).sum() / den
        b -= c * (b * c).sum() / den
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / den) if den > 1e-10 else 0.0


def dcor(x, y, task):
    a = cdist(x, x) / np.sqrt(x.shape[1])
    b = (y[:, None] != y[None, :]).astype(float) if task == "classification" else np.abs(y[:, None] - y[None, :])
    a = a - a.mean(0) - a.mean(1)[:, None] + a.mean()
    b = b - b.mean(0) - b.mean(1)[:, None] + b.mean()
    den = np.sqrt(np.mean(a * a) * np.mean(b * b))
    return float(np.sqrt(max(0, np.mean(a * b) / den))) if den > 0 else 0.0


def gain(dy, dx, dz):
    p = np.argsort(rankdata(dx, axis=1) + rankdata(dz, axis=1), axis=1, kind="stable")[:, :5]
    return (
        float(dy[:, :5].mean() - np.take_along_axis(dy, p, axis=1).mean()),
        float(np.take_along_axis(dx, p, axis=1).mean() / max(dx[:, :5].mean(), 1e-12)),
    )


def class_profile_contrast(X, y, reference, query, source=None):
    """Distance to the recorded class's reference mean minus distance to the nearest other class mean (positive:
    closer to another class), with that class. Unknown reference class abstains (NaN, None).

    The class means for each query leave out the reference rows that are not independent of it: rows of its declared
    source group (``source``: integer codes per frame row, -1 = none) and exact copies of its features. A class with no
    remaining reference rows is unavailable for that query.
    """
    reference, query = np.asarray(reference), np.asarray(query)
    classes = np.unique(y[reference])
    nq, p = len(query), X.shape[1]
    ids = {}  # exact-copy keys from row bytes: no sorted copy of the feature matrix
    dup = np.fromiter(
        (ids.setdefault((np.asarray(X[i], dtype=float) + 0.0).tobytes(), len(ids)) for i in np.r_[reference, query]),
        np.int64,
    )
    dref, dq = dup[: len(reference)], dup[len(reference) :]
    sref = np.full(len(reference), -1) if source is None else np.asarray(source)[reference]
    sq = np.full(nq, -1) if source is None else np.asarray(source)[query]
    d = np.full((nq, len(classes)), np.inf)
    for ci, c in enumerate(classes):
        rows = reference[y[reference] == c]
        inc = y[reference] == c
        xs, ds_, ss = X[rows], dref[inc], sref[inc]
        total, count = xs.sum(0), len(rows)
        sub = np.zeros((nq, p))
        nsub = np.zeros(nq)
        # exact copies of the query
        near = np.isin(ds_, dq)  # only reference rows that copy some query are summed
        if near.any():
            sums = pd.DataFrame(xs[near]).groupby(ds_[near]).sum()
            cnt = pd.Series(ds_[near]).value_counts()
            hit = np.isin(dq, sums.index)
            sub[hit] += sums.loc[dq[hit]].to_numpy()
            nsub[hit] += cnt.loc[dq[hit]].to_numpy()
        # rows of the query's source group (not already removed as copies)
        keyed = (ss >= 0) & np.isin(ss, sq)  # only sources that some query belongs to
        if keyed.any():
            sums_s = pd.DataFrame(xs[keyed]).groupby(ss[keyed]).sum()
            cnt_s = pd.Series(ss[keyed]).value_counts()
            pair = pd.DataFrame(xs[keyed]).groupby([ss[keyed], ds_[keyed]]).sum()
            cnt_p = pd.Series(1, index=pd.MultiIndex.from_arrays([ss[keyed], ds_[keyed]])).groupby(level=[0, 1]).sum()
            hs = (sq >= 0) & np.isin(sq, sums_s.index)
            if hs.any():
                sub[hs] += sums_s.loc[sq[hs]].to_numpy()
                nsub[hs] += cnt_s.loc[sq[hs]].to_numpy()
                keys = pd.MultiIndex.from_arrays([sq[hs], dq[hs]])
                inter = keys.isin(pair.index)
                if inter.any():
                    idx = np.flatnonzero(hs)[inter]
                    sub[idx] -= pair.loc[keys[inter]].to_numpy()
                    nsub[idx] -= cnt_p.loc[keys[inter]].to_numpy()
        left = count - nsub
        ok = left > 0
        cent = (total[None, :] - sub[ok]) / left[ok, None]
        d[ok, ci] = np.sqrt(((X[query[ok]] - cent) ** 2).sum(1))
    pos = np.searchsorted(classes, y[query])
    known = (pos < len(classes)) & (classes[np.minimum(pos, len(classes) - 1)] == y[query])
    own = np.where(known, d[np.arange(nq), np.minimum(pos, len(classes) - 1)], np.nan)
    own[~np.isfinite(own)] = np.nan  # the recorded class has no independent reference rows left
    other = d.copy()
    other[np.arange(nq)[known], pos[known]] = np.inf
    alt = classes[other.argmin(1)].astype(object)
    best = other.min(1)
    alt[~known | ~np.isfinite(best)] = None
    contrast = own - best
    contrast[~np.isfinite(contrast)] = np.nan
    return contrast, alt


def pooled_margin(y, reference, query, neighbors):
    """Alternative minus recorded label share; unknown reference class abstains."""
    classes = np.unique(np.r_[y[reference], y[query]])
    freq = np.column_stack([(y[neighbors] == v).mean(1) for v in classes])
    obs = np.searchsorted(classes, y[query])
    alt = freq.copy()
    alt[np.arange(len(query)), obs] = -1
    best = alt.argmax(1)
    margin = alt[np.arange(len(query)), best] - freq[np.arange(len(query)), obs]
    unseen = ~np.isin(y[query], y[reference])
    margin[unseen] = np.nan
    alternatives = classes[best].astype(object)
    alternatives[unseen] = None
    return margin, alternatives, unseen
