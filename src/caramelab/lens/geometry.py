"""Reference-only feature geometry and exact batched neighbor matching."""

import numpy as np
from scipy.spatial.distance import cdist
from .schema import numeric, finite, missing, cat
import pandas as pd


def encode(df, cols, ref, budget):
    """Reference-only scaling, categorical one-hot / sqrt(2) (unit mismatch distance).
    Unseen categories and missing input abstain for geometry; no hidden imputation."""
    if len(df) * 8 * 2 > budget.max_bytes:
        return (
            None,
            np.ones(len(df), bool),
            [],
            MEMORY_SKIP,
        )
    arrays = []
    valid = np.ones(len(df), bool)
    spec = []
    count = 0
    for c in cols:
        s = df[c]
        miss = missing(s)
        valid &= ~miss
        if numeric(s):
            x = finite(s)
            v = x[ref]
            v = v[np.isfinite(v)]
            if not len(v):
                valid[:] = False
                spec.append({"column": c, "status": "no_reference_values"})
                continue
            mu = float(v.mean())
            sd = float(v.std())
            if not np.isfinite(mu) or not np.isfinite(sd):
                return (None, valid, spec, "nonfinite reference moments; rescale input")
            if sd <= 1e-10:
                valid &= np.isclose(x, mu, rtol=0, atol=1e-10)
                spec.append(
                    {
                        "column": c,
                        "status": "constant_reference",
                        "mean": mu,
                        "out_of_reference_rows": int((~miss & ~np.isclose(x, mu, rtol=0, atol=1e-10)).sum()),
                    }
                )
                continue
            dims = 1
            if len(df) * (count + dims) * 8 * 2 > budget.max_bytes:
                return (
                    None,
                    valid,
                    spec,
                    MEMORY_SKIP,
                )
            a = ((x - mu) / sd)[:, None]
            valid &= np.isfinite(a[:, 0]) & (np.abs(a[:, 0]) < 1e145)
            sp = {"column": c, "status": "active", "mean": mu, "sd": sd}
        else:
            v = cat(s)
            levels = sorted(v.iloc[ref].dropna().unique().tolist())
            if not levels:
                valid[:] = False
                spec.append({"column": c, "status": "no_reference_values"})
                continue
            if len(levels) > 50:
                return (
                    None,
                    valid,
                    spec,
                    f"categorical feature {c} exceeds 50 reference levels; declare ID/metadata or encode explicitly",
                )
            seen = v.isin(levels).to_numpy()
            valid &= seen
            if len(levels) == 1:
                spec.append(
                    {
                        "column": c,
                        "status": "constant_reference",
                        "levels": levels,
                        "out_of_reference_rows": int((~miss & ~seen).sum()),
                    }
                )
                continue
            dims = len(levels)
            if len(df) * (count + dims) * 8 * 2 > budget.max_bytes:
                return (
                    None,
                    valid,
                    spec,
                    MEMORY_SKIP,
                )
            a = np.column_stack([v.eq(level).fillna(False).to_numpy(dtype=float) for level in levels]) / np.sqrt(2)
            sp = {
                "column": c,
                "status": "active",
                "levels": levels,
                "out_of_reference_rows": int((~miss & ~seen).sum()),
            }
        count += dims
        spec.append(sp)
        if count > budget.max_encoded:
            return (
                None,
                valid,
                spec,
                "Not assessed: over the dimension budget (encoded dimensions exceed Budget.max_encoded); raise it or select features",
            )
        arrays.append(a)
    if not arrays:
        return (None, valid, spec, "no active feature dimensions")
    return (np.column_stack(arrays), valid, spec, None)


def nearest(x, ref, q, k, batch):
    ids = []
    ds = []
    for start in range(0, len(q), batch):
        d = cdist(x[q[start : start + batch]], x[ref]) / np.sqrt(x.shape[1])
        ix = np.argsort(d, axis=1, kind="stable")[:, :k]
        ids.append(ref[ix])
        ds.append(np.take_along_axis(d, ix, 1))
    return (np.concatenate(ids), np.concatenate(ds))


EXACT = 1e-12
MEMORY_SKIP = (
    "Not assessed: over the memory budget (the encoded work array exceeds Budget.max_working_mb); "
    "raise it or select features"
)  # normalized distance at or below which two feature vectors are exact duplicates


def nearest_independent(x, ref, q, k, batch, source=None):
    """k nearest reference rows that are independent of each query.

    Exact feature duplicates of the query and rows sharing its declared source group (``source``: integer codes,
    -1 = none) are not independent evidence and are excluded before ranking. Excluded or missing neighbours get an
    infinite distance, so a query left with fewer than k eligible rows is visibly unmatched. Returns (ids, distances,
    excluded rows per query).
    """
    ids, ds, excluded = [], [], []
    for start in range(0, len(q), batch):
        qq = q[start : start + batch]
        d = cdist(x[qq], x[ref]) / np.sqrt(x.shape[1])
        drop = d <= EXACT
        if source is not None:
            sq, sr = source[qq][:, None], source[ref][None, :]
            drop |= (sq == sr) & (sq >= 0)
        d[drop] = np.inf
        excluded.append(drop.sum(1))
        ix = np.argsort(d, axis=1, kind="stable")[:, :k]
        ids.append(ref[ix])
        ds.append(np.take_along_axis(d, ix, 1))
    return np.concatenate(ids), np.concatenate(ds), np.concatenate(excluded)


def audit_geometry(r, df, X, gr, spec, budget, sample):
    """Reference spectral structure and held-out neighborhood recall."""
    if len(gr[0]) >= 30 and len(gr[0]) * X.shape[1] * 8 * 5 <= budget.max_bytes:
        ref = gr[0]
        z = X[ref] - X[ref].mean(0)
        _, s, vt = np.linalg.svd(z, full_matrices=False)
        v = s * s
        total = v.sum()
        if total > 0:
            share = v / total
            er = float(np.exp(-np.sum(share[share > 0] * np.log(share[share > 0]))))
            d90 = int(np.searchsorted(np.cumsum(share), 0.9) + 1)
            r.table(
                "spectrum",
                pd.DataFrame(
                    {"dimension": np.arange(1, len(v) + 1), "variance_share": share, "cumulative": np.cumsum(share)}
                ),
            )
            ncols = [x["column"] for x in spec if x["status"] == "active" and "sd" in x]
            pairs = []
            if len(ncols) > 1:
                co = np.corrcoef(df.iloc[ref][ncols].to_numpy(float), rowvar=False)
                ii, jj = np.triu_indices(len(ncols), 1)
                for i, j in zip(ii, jj):
                    if abs(co[i, j]) >= 0.95:
                        pairs.append({"a": ncols[i], "b": ncols[j], "r": float(co[i, j])})
            r.table("redundant_pairs", pd.DataFrame(pairs, columns=["a", "b", "r"]))
            r.add(
                "geometry",
                "spectral_redundancy",
                "descriptive",
                "warning" if pairs else "info",
                f"Effective rank {er:.2f}; {len(pairs)} numeric pairs have |r| ≥ 0.95.",
                {"effective_rank": er, "d90": d90, "correlated_pairs": len(pairs), "reference_n": len(ref)},
                "spectrum",
                "scree",
                "Preserving variance does not guarantee preserving target or local geometry.",
            )
            if len(gr[2]) >= 30:
                q = sample(gr[2], min(budget.geometry, max(30, int(np.sqrt(budget.max_bytes / 48)))))
                zq = X[q] - X[ref].mean(0)
                d0 = cdist(zq, zq)
                d1 = cdist(zq @ vt[:d90].T, zq @ vt[:d90].T)
                np.fill_diagonal(d0, np.inf)
                np.fill_diagonal(d1, np.inf)
                k = min(15, len(q) - 2)
                o0 = np.argsort(d0, axis=1)[:, : k + 1]
                o1 = np.argsort(d1, axis=1)[:, : k + 1]
                good = ~(
                    np.isclose(np.take_along_axis(d0, o0, 1)[:, k - 1], np.take_along_axis(d0, o0, 1)[:, k])
                    | np.isclose(np.take_along_axis(d1, o1, 1)[:, k - 1], np.take_along_axis(d1, o1, 1)[:, k])
                )
                recall = (
                    float(np.mean([len(set(o0[i, :k]) & set(o1[i, :k])) / k for i in np.flatnonzero(good)]))
                    if good.sum() >= 20
                    else None
                )
                r.add(
                    "geometry",
                    "projection_preservation",
                    "descriptive" if recall is not None else "inconclusive",
                    "warning" if recall is not None and recall < 0.9 else "info",
                    "Held-out neighbor preservation at reference 90% variance dimension.",
                    {"recall": recall, "query_rows": len(q), "non_tied_coverage": float(good.mean()), "dimension": d90},
                    None,
                    None,
                    "Use geometry and coverage, not variance alone, to evaluate compression.",
                )
        else:
            r.add("geometry", "spectral_redundancy", "inconclusive", "info", "Complete reference geometry collapsed.")
    else:
        r.add(
            "geometry",
            "spectral_redundancy",
            "inconclusive",
            "info",
            "Fewer than 30 complete reference rows or spectral work-array budget exceeded.",
        )
