"""Target-blind representation audit: geometry, graph, paired views and joint shift.

No fitted classifier, clusterer or dimensionality-reduction model. All geometry
is metric-dependent. Only explicitly asserted IID two-sample tests are inferential.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from .geometry import encode
from .calibration import holm

SCALES = (5, 10, 20)


def sample(ix, cap, rng):
    ix = np.asarray(ix, int)
    return np.sort(rng.choice(ix, cap, replace=False)) if len(ix) > cap else np.sort(ix)


def distance(x, q, r):
    return cdist(x[q], x[r]) / np.sqrt(x.shape[1])


def top_order(d, k):
    o = np.argsort(d, axis=1, kind="stable")
    v = np.take_along_axis(d, o[:, : k + 1], axis=1)
    good = np.isfinite(v[:, k]) & ~np.isclose(v[:, k - 1], v[:, k], rtol=1e-9, atol=1e-12)
    return o[:, :k], good, v


def gini(v):
    z = np.sort(np.asarray(v, float))
    n = len(z)
    if not n or z.sum() == 0:
        return None
    return float((2 * np.dot(np.arange(1, n + 1), z) / (n * z.sum())) - (n + 1) / n)


def geometry_rows(x, ref, q):
    d = distance(x, q, ref)
    o, good, v = top_order(d, 20)
    med = np.median(d, axis=1)
    means = d.mean(1)
    f = pd.DataFrame(
        {
            "row_position": q,
            "nearest": v[:, 0],
            "second": v[:, 1],
            "median_reference_distance": med,
            "distance_cv": np.divide(d.std(1), means, out=np.full(len(q), np.nan), where=means > 0),
            "nearest_median_ratio": np.divide(v[:, 0], med, out=np.full(len(q), np.nan), where=med > 0),
        }
    )
    f["two_nn_valid"] = (
        (v[:, 0] > 1e-12) & (v[:, 1] > v[:, 0] * (1 + 1e-9)) & ~np.isclose(v[:, 1], v[:, 2], rtol=1e-9, atol=1e-12)
    )
    f["log_two_nn_ratio"] = np.log(np.divide(v[:, 1], v[:, 0], out=np.ones(len(q)), where=f.two_nn_valid.to_numpy()))
    for k in SCALES:
        f[f"radius_{k}"] = v[:, k - 1]
        f[f"untied_{k}"] = np.isfinite(v[:, k]) & ~np.isclose(v[:, k - 1], v[:, k], rtol=1e-9, atol=1e-12)
        # k-neighborhood local dimension (k-2)/sum log(r_k/r_j), unstable with ties.
        goodk = f[f"untied_{k}"].to_numpy() & (v[:, 0] > 1e-12)
        log = np.log(np.divide(v[:, k - 1, None], v[:, : k - 1], out=np.ones((len(q), k - 1)), where=goodk[:, None]))
        den = log.sum(1)
        valid = goodk & (den > 1e-10)
        f[f"local_dimension_{k}"] = np.divide(k - 2, den, out=np.full(len(q), np.nan), where=valid)
    return f, o


def geometry_profile(r, X, ref, d, e, budget):
    if min(len(ref), len(d), len(e)) < 30 or 32 * len(ref) * max(len(d), len(e)) > budget.max_bytes // 2:
        r.add(
            "representation",
            "geometry_profile",
            "unsupported",
            "info",
            "Insufficient geometry support or work-array budget.",
        )
        return
    fd, od = geometry_rows(X, ref, d)
    fe, oe = geometry_rows(X, ref, e)
    rows = []
    hub = []
    for part, f, o in [("discovery", fd, od), ("evaluation", fe, oe)]:
        keep = f.two_nn_valid.to_numpy()
        den = f.loc[keep, "log_two_nn_ratio"].sum()
        rows.append(
            {
                "partition": part,
                "neighbors": 2,
                "rows": len(f),
                "eligible": int(keep.sum()),
                "dimension_estimate": float(keep.sum() / den) if keep.sum() >= 30 and den > 1e-10 else None,
                "dimension_definition": "TwoNN ratio exponential MLE",
                "median_radius": float(f.second.median()),
                "outside_discovery_support": None,
            }
        )
        for k in SCALES:
            cut = float(fd.loc[fd[f"untied_{k}"], f"radius_{k}"].quantile(0.95))
            v = f[f"local_dimension_{k}"].dropna()
            good = f[f"untied_{k}"].to_numpy()
            outside = f[f"radius_{k}"] > cut if np.isfinite(cut) else pd.Series(np.nan, index=f.index)
            f[f"outside_support_{k}"] = outside
            rows.append(
                {
                    "partition": part,
                    "neighbors": k,
                    "rows": len(f),
                    "eligible": len(v),
                    "dimension_estimate": float(v.median()) if len(v) >= 30 else None,
                    "dimension_definition": "median local k-NN ratio estimator",
                    "median_radius": float(f.loc[good, f"radius_{k}"].median()) if good.any() else None,
                    "outside_discovery_support": float(outside[good].mean())
                    if good.any() and np.isfinite(cut)
                    else None,
                }
            )
            indeg = np.bincount(o[good, :k].ravel(), minlength=len(ref))
            for i, c in zip(ref, indeg):
                hub.append({"partition": part, "neighbors": k, "reference_position": i, "in_degree": int(c)})
    t = pd.DataFrame(rows)
    r.table("representation_scales", t)
    r.table("representation_rows", fe)
    ht = pd.DataFrame(hub)
    r.table("representation_hubs", ht)
    hs = []
    for (part, k), z in ht.groupby(["partition", "neighbors"]):
        v = z.in_degree.to_numpy()
        total = v.sum()
        hs.append(
            {
                "partition": part,
                "neighbors": k,
                "reference_n": len(v),
                "edge_n": int(total),
                "indegree_gini": gini(v),
                "unused_fraction": float((v == 0).mean()),
                "top_10pct_edge_share": float(np.sort(v)[-max(1, int(np.ceil(0.1 * len(v)))) :].sum() / total)
                if total
                else None,
            }
        )
    r.table("representation_hub_summary", pd.DataFrame(hs))
    ev = t[t.partition == "evaluation"].set_index("neighbors")
    usable = ev.loc[10, "outside_discovery_support"]
    dim = ev.loc[2, "dimension_estimate"]
    r.add(
        "representation",
        "geometry_profile",
        "descriptive" if pd.notna(dim) or pd.notna(usable) else "inconclusive",
        "review",
        "Multiscale local dimension, distance concentration and discovery-defined reference support.",
        {
            "encoded_dimensions": X.shape[1],
            "evaluation_n": len(e),
            "two_nn_eligible": int(ev.loc[2, "eligible"]),
            "two_nn_dimension": float(dim) if pd.notna(dim) else None,
            "outside_support_k10": float(usable) if pd.notna(usable) else None,
            "median_distance_cv": float(fe.distance_cv.median()),
            "median_nearest_median_ratio": float(fe.nearest_median_ratio.median()),
        },
        "representation_scales",
        "representation_dimension_plot",
        "TwoNN ratio MLE and median local k estimates require locally approximately uniform continuous geometry; "
        "duplicates/ties excluded, finite density and curvature bias possible. Not true manifold dimension, OOD "
        "ground truth or a calibrated test.",
    )
    r.add(
        "representation",
        "hubness",
        "descriptive",
        "info",
        "Reference-point neighbor in-degree concentration at fixed scales.",
        {},
        "representation_hub_summary",
        "representation_hub_plot",
        "Unused reference rows and hubs are metric/sample dependent. A common hub can be a genuine dense region, "
        "not a defective observation.",
    )


def graph_stats(x, scales=SCALES):
    d = cdist(x, x)
    np.fill_diagonal(d, np.inf)
    n = len(x)
    out = []
    for k in scales:
        z, good, _ = top_order(d, k)
        i = np.repeat(np.arange(n), k)
        j = z.ravel()
        keep = good[i] & good[j]
        adj = csr_matrix((np.ones(int(keep.sum()), dtype=bool), (i[keep], j[keep])), shape=(n, n))
        eligible = np.flatnonzero(good)
        m = len(eligible)
        if m:
            mutual = adj.minimum(adj.T)[eligible][:, eligible]
            ncomp, labels = connected_components(mutual, directed=False)
            sizes = np.bincount(labels)
            deg = np.asarray(mutual.sum(1)).ravel()
            largest = float(sizes.max() / m)
            isolated = float((deg == 0).mean())
            components5 = int((sizes >= 5).sum())
        else:
            largest = isolated = None
            ncomp = components5 = 0
        out.append(
            {
                "neighbors": k,
                "rows": n,
                "eligible": m,
                "components": int(ncomp),
                "components_at_least_5": components5,
                "largest_component_fraction": largest,
                "isolated_fraction": isolated,
            }
        )
    return out


def product_shuffle(x, spec, rng):
    """Original encoded feature blocks permuted intact; one-hot never fragmented."""
    z = x.copy()
    start = 0
    for s in spec:
        if s["status"] != "active":
            continue
        n = 1 if "sd" in s else len(s["levels"])
        z[:, start : start + n] = x[rng.permutation(len(x)), start : start + n]
        start += n
    if start != x.shape[1]:
        raise ValueError("encoding block mismatch")
    return z


def graph_audit(r, X, spec, ref, d, e, cfg, budget, rng):
    n = min(len(ref), len(d), len(e), cfg.graph_rows, budget.geometry)
    if n < 30 or 32 * n * n > budget.max_bytes // 2:
        r.add(
            "representation", "graph_connectivity", "unsupported", "info", "Graph sample or work budget insufficient."
        )
        return
    rows = []
    base = X[sample(ref, n, rng)]
    for name, z in [("reference", base), ("discovery", X[sample(d, n, rng)]), ("evaluation", X[sample(e, n, rng)])]:
        rows.extend(dict(partition=name, **s) for s in graph_stats(z))
    for j in range(cfg.product_controls):
        rows.extend(
            dict(partition=f"product_control_{j + 1}", **s) for s in graph_stats(product_shuffle(base, spec, rng))
        )
    t = pd.DataFrame(rows)
    r.table("representation_graph", t)
    r.add(
        "representation",
        "graph_connectivity",
        "descriptive" if t.eligible.max() >= 30 else "inconclusive",
        "review",
        "Mutual-neighbor graph connectivity at fixed scales, with block-preserving product-marginal controls.",
        {"equal_rows_per_graph": n, "product_controls": cfg.product_controls},
        "representation_graph",
        "representation_graph_plot",
        "Connected components are graph diagnostics, not fitted clusters. Product-marginal shuffling preserves each "
        "encoded feature block, breaks cross-feature dependence; not a null test of clustering. Excluded tied nodes "
        "alter graph support; compare only with coverage.",
    )


def mmd_kernels(x, reference):
    """Reference-fixed bandwidth and normalized degree-2 moment kernel."""
    d = cdist(reference, reference, "sqeuclidean")
    med = float(np.median(d[np.triu_indices(len(reference), 1)]))
    if not np.isfinite(med) or med <= 1e-14:
        return None, None
    dist = cdist(x, x, "sqeuclidean")
    return [np.exp(-dist / (2 * med)), (x @ x.T / x.shape[1]) ** 2], med


def mmd_stat(K, n):
    w = np.r_[np.ones(n), -np.ones(n)] / n
    return max(0.0, float(w @ K @ w))


def mmd_test(X, reference, d, e, cfg, budget, rng, allow_inference):
    """Equal samples and shared permutation sequence across two fixed kernels."""
    n = min(len(d), len(e), cfg.mmd_rows)
    if n < 30 or 8 * (2 * n) ** 2 * 4 > budget.max_bytes // 2:
        return None, None
    dd = sample(d, n, rng)
    ee = sample(e, n, rng)
    rr = sample(reference, min(cfg.mmd_rows, len(reference)), rng)
    kernels, med = mmd_kernels(X[np.r_[dd, ee]], X[rr])
    if kernels is None or not all(np.isfinite(K).all() for K in kernels):
        return None, None
    rows = []
    reps = cfg.permutations if allow_inference else 0
    # Uniform balanced partitions, independent of kernel values; identical draws for both kernels.
    if reps and reps * 2 * n * 8 > budget.max_bytes // 4:
        return None, None
    W = np.empty((reps, 2 * n)) if reps else None
    if reps:
        signs = np.r_[np.ones(n), -np.ones(n)] / n
        for i in range(reps):
            W[i] = rng.permutation(signs)
    for name, K in zip(("rbf", "quadratic_second_moment"), kernels):
        obs = mmd_stat(K, n)
        k = None
        p = None
        q95 = None
        if reps:
            null = np.concatenate([np.sum((W[i : i + 64] @ K) * W[i : i + 64], axis=1) for i in range(0, reps, 64)])
            k = int(np.sum(null >= obs - 1e-12))
            p = (k + 1) / (reps + 1)
            q95 = float(np.quantile(null, 0.95))
        rows.append(
            {
                "kernel": name,
                "sample_per_partition": n,
                "mmd_squared": obs,
                "null_q95": q95,
                "exceedances": k,
                "p_raw": p,
            }
        )
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p_raw) if reps else np.nan
    t["reject_holm"] = t.p_holm <= cfg.alpha
    return t, {
        "reference_bandwidth_squared": med,
        "permutations": reps,
        "alpha": cfg.alpha,
        "sample_per_partition": n,
        "inference_enabled": bool(reps),
        "minimum_p": 1 / (reps + 1) if reps else None,
    }


def shift_audit(r, X, ref, d, e, cfg, budget, rng, mode, time_col, entity):
    allowed = cfg.assume_iid and mode == "iid" and not time_col and not entity
    t, meta = mmd_test(X, ref, d, e, cfg, budget, rng, allowed)
    if t is None:
        r.add(
            "representation",
            "joint_shift",
            "unsupported",
            "info",
            "MMD collapsed bandwidth or sample/work budget exceeded.",
        )
        return
    r.table("representation_joint_shift", t)
    meta.update(
        {
            "requested_permutations": cfg.permutations,
            "assume_iid": cfg.assume_iid,
            "rejected": int(t.reject_holm.sum()) if meta["inference_enabled"] else None,
        }
    )
    r.add(
        "representation",
        "joint_shift",
        "measured" if meta["inference_enabled"] else "descriptive",
        "review",
        "Reference-fixed two-kernel MMD discovery versus evaluation."
        + (
            " IID permutation family calibrated."
            if meta["inference_enabled"]
            else " No p-values: IID inference not requested or ineligible."
        ),
        meta,
        "representation_joint_shift",
        "representation_shift_plot",
        "RBF and quadratic second-moment kernels test joint-distribution differences. Exchangeability must hold "
        "conditional on reference encoding and eligible-row scope; structured dependence refuses IID p-values. Holm "
        "covers these two tests only, separate from any supervised calibration family. Non-rejection is not "
        "equivalence; magnitude depends on kernel.",
    )


def ranking(d, k):
    order, good, _ = top_order(d, k)
    ranks = rankdata(d, axis=1, method="average")
    return order, good, ranks


def fidelity_rows(base, other, k):
    """Rectangular query-to-reference trustworthiness and continuity; average tied ranks."""
    bo, bg, br = base
    oo, og, orr = other
    m = br.shape[1]
    if k >= m / 2:
        raise ValueError("k must be less than half reference size")
    common = bg & og
    overlap = np.sum(np.any(bo[:, :, None] == oo[:, None, :], axis=2), axis=1) / k
    # Penalties zero for features in original top-k; boundary ties excluded.
    trank = np.take_along_axis(br, oo, axis=1)
    crank = np.take_along_axis(orr, bo, axis=1)
    denom = k * (2 * m - 3 * k + 1) / 2
    trust = 1 - np.maximum(trank - k, 0).sum(1) / denom
    continuity = 1 - np.maximum(crank - k, 0).sum(1) / denom
    aa = br - br.mean(1, keepdims=True)
    bb = orr - orr.mean(1, keepdims=True)
    den = np.linalg.norm(aa, axis=1) * np.linalg.norm(bb, axis=1)
    corr = np.divide(np.sum(aa * bb, 1), den, out=np.full(len(br), np.nan), where=den > 0)
    return pd.DataFrame(
        {
            "eligible": common,
            "overlap": overlap,
            "trustworthiness": np.clip(trust, 0, 1),
            "continuity": np.clip(continuity, 0, 1),
            "rank_correlation": corr,
        }
    )


def compare_views(r, base, valid, variants, groups, gr, df, cfg, budget, rng):
    """Declared row-aligned alternative views, fixed all-valid common sample."""
    if not variants:
        return
    arrays = {"baseline": base}
    mask = valid.copy()
    status = []
    size = base.nbytes
    for name, frame in variants.items():
        if len(frame.columns) > budget.max_features:
            status.append(
                {
                    "representation": name,
                    "status": "unsupported",
                    "reason": "raw feature budget exceeded",
                    "encoded_dimensions": None,
                    "eligible_rows": None,
                }
            )
            continue
        x, v, _, err = encode(frame, list(frame), groups[0], budget)
        if err:
            status.append(
                {
                    "representation": name,
                    "status": "unsupported",
                    "reason": err,
                    "encoded_dimensions": None,
                    "eligible_rows": int(v.sum()),
                }
            )
            continue
        if size + x.nbytes > budget.max_bytes:
            status.append(
                {
                    "representation": name,
                    "status": "unsupported",
                    "reason": "combined encoded-view budget exceeded",
                    "encoded_dimensions": x.shape[1],
                    "eligible_rows": int(v.sum()),
                }
            )
            continue
        arrays[name] = x
        size += x.nbytes
        mask &= v
        status.append(
            {
                "representation": name,
                "status": "included",
                "reason": "",
                "encoded_dimensions": x.shape[1],
                "eligible_rows": int(v.sum()),
            }
        )
    r.table("representation_view_scope", pd.DataFrame(status))
    if len(arrays) < 2:
        r.add(
            "representation",
            "view_comparison",
            "unsupported",
            "info",
            "No alternative representation has supported geometry.",
        )
        return
    # Use common eligible rows from raw partitions; same reference and query samples across all views.
    rr = sample(groups[0][mask[groups[0]]], budget.saturation_reference, rng)
    dd = sample(groups[1][mask[groups[1]]], budget.saturation_queries, rng)
    ee = sample(groups[2][mask[groups[2]]], budget.saturation_queries, rng)
    scales = [k for k in SCALES if k < len(rr) / 2]
    if (
        min(len(rr), len(dd), len(ee)) < 30
        or not scales
        or size + 40 * len(rr) * max(len(dd), len(ee)) * len(arrays) > budget.max_bytes
    ):
        r.add(
            "representation",
            "view_comparison",
            "unsupported",
            "info",
            "Common view coverage or joint rank-array budget insufficient.",
            {"reference_n": len(rr), "discovery_n": len(dd), "evaluation_n": len(ee)},
        )
        return
    r.table(
        "representation_view_positions",
        pd.DataFrame(
            [(name, int(i)) for name, ix in [("reference", rr), ("discovery", dd), ("evaluation", ee)] for i in ix],
            columns=["partition", "row_position"],
        ),
    )
    rows = []
    detail = []
    for part, q in [("discovery", dd), ("evaluation", ee)]:
        cache = {name: distance(x, q, rr) for name, x in arrays.items()}
        for k in scales:
            vals = {name: ranking(d, k) for name, d in cache.items()}
            keep = np.logical_and.reduce([g for _, g, _ in vals.values()])
            for name, v in vals.items():
                if name == "baseline":
                    continue
                t = fidelity_rows(vals["baseline"], v, k)
                t["eligible"] = keep
                t["row_position"] = q
                t["representation"] = name
                t["partition"] = part
                t["neighbors"] = k
                detail.append(t)
                z = t[keep]
                rows.append(
                    {
                        "partition": part,
                        "representation": name,
                        "neighbors": k,
                        "reference_n": len(rr),
                        "query_n": len(q),
                        "eligible": len(z),
                        **{
                            key: float(z[key].mean()) if len(z) >= 20 else None
                            for key in ("overlap", "trustworthiness", "continuity", "rank_correlation")
                        },
                        "chance_overlap": k / len(rr),
                    }
                )
    t = pd.DataFrame(rows)
    r.table("representation_comparison", t)
    r.table("representation_comparison_rows", pd.concat(detail, ignore_index=True))
    r.add(
        "representation",
        "view_comparison",
        "descriptive" if t.overlap.notna().any() else "inconclusive",
        "review",
        "Compare declared alternate feature spaces against the user-supplied baseline on identical rows and panels.",
        {
            "included_alternatives": len(arrays) - 1,
            "unsupported_alternatives": len(variants) - len(arrays) + 1,
            "reference_n": len(rr),
            "discovery_n": len(dd),
            "evaluation_n": len(ee),
            "common_valid_rows": int(mask.sum()),
        },
        "representation_comparison",
        "representation_comparison_plot",
        "Baseline is a comparator, not semantic ground truth. Rank overlap, rectangular trustworthiness and "
        "continuity measure agreement under independently reference-standardized Euclidean geometry, not semantic "
        "correctness. Boundary ties excluded on ALL views per scale. Alternative omission or common complete-case "
        "selection can bias scope. No nuisance label or feature deletion without external anchor.",
    )


def audit_representation(r, df, X, valid, spec, groups, gr, variants, cfg, budget, mode, time_col, entity):
    if cfg is None:
        return
    rng = np.random.default_rng(budget.seed + 902)
    ref = sample(gr[0], budget.saturation_reference, rng)
    d = sample(gr[1], budget.saturation_queries, rng)
    e = sample(gr[2], budget.saturation_queries, rng)
    if min(len(ref), len(d), len(e)) < 30:
        r.add(
            "representation", "geometry_profile", "inconclusive", "info", "Fewer than 30 eligible rows in a partition."
        )
        return
    geometry_profile(r, X, ref, d, e, budget)
    graph_audit(r, X, spec, ref, d, e, cfg, budget, rng)
    shift_audit(r, X, ref, d, e, cfg, budget, rng, mode, time_col, entity)
    compare_views(r, X, valid, variants, groups, gr, df, cfg, budget, rng)
