"""Automatic observed-feature deletion stress. No model fits or causal claims."""

import numpy as np
import pandas as pd
from .saturation import block_distance, match, subsample
from .schema import missing, finite, cat


def automatic_blocks(spec, correlated):
    """Reference correlation connected components; transitive, not all-pairs cliques."""
    dims = {}
    start = 0
    for record in spec:
        if record["status"] != "active":
            continue
        size = 1 if "sd" in record else len(record["levels"])
        dims[record["column"]] = list(range(start, start + size))
        start += size
    parent = {a: a for a in dims}

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for row in correlated.itertuples(index=False):
        if row.a in parent and row.b in parent:
            parent[root(row.a)] = root(row.b)
    groups = {}
    for a in dims:
        groups.setdefault(root(a), []).append(a)
    return list(groups.values()), dims


def audit_ablation(r, X, gr, spec, df, target, task, budget):
    blocks, dims = automatic_blocks(spec, r.tables.get("redundant_pairs", pd.DataFrame(columns=["a", "b"])))
    blocks = [b for b in blocks if sum(len(dims[a]) for a in b) < X.shape[1]]
    if not blocks:
        r.add("geometry", "observed_ablation", "inconclusive", "info", "No proper reference feature block to remove.")
        return
    # Choose largest blocks (reference only), then highest discovery marginal
    # information blocks; tie by name. No evaluation-derived ordering.
    limit = min(budget.ablation_groups, 12, len(blocks))
    seq = []
    redundancy = sorted([b for b in blocks if len(b) > 1], key=lambda b: (-len(b), b[0]))
    seq += redundancy[: max(1, limit // 2)]
    rel = r.tables.get("nonlinear_marginal")
    scores = {}
    if rel is not None:
        scores = dict(zip(rel.feature, pd.to_numeric(rel.discovery_adjusted, errors="coerce").fillna(-np.inf)))
    other = sorted(
        [b for b in blocks if b not in seq],
        key=lambda b: (-max((scores.get(a, -np.inf) for a in b), default=-np.inf), b[0]),
    )
    seq = (seq + other)[:limit]
    rng = np.random.default_rng(budget.seed + 505)
    if target:
        miss = missing(df[target])
        gr = [p[~miss[p]] for p in gr]
        y = finite(df[target]) if task == "regression" else cat(df[target]).to_numpy()
    else:
        y = np.zeros(len(df))
    rr = subsample(gr[0], budget.saturation_reference, rng)
    dd = subsample(gr[1], budget.saturation_queries, rng)
    ee = subsample(gr[2], budget.saturation_queries, rng)
    if min(len(rr), len(dd), len(ee)) < 30 or len(rr) * max(len(dd), len(ee)) * 8 * 6 > budget.max_bytes // 2:
        r.add(
            "geometry",
            "observed_ablation",
            "unsupported",
            "info",
            "Insufficient support or work-array budget for matched block deletion.",
        )
        return
    scale = float(np.std(y[rr])) if task == "regression" else 1.0
    if not np.isfinite(scale) or scale <= 1e-10:
        r.add("geometry", "observed_ablation", "inconclusive", "info", "Collapsed target in ablation reference sample.")
        return

    def comparison(z, q):
        return match(block_distance(z, q, rr), y, q, rr, task, scale)

    bd = comparison(X, dd)
    be = comparison(X, ee)
    rows = []
    members = []
    for i, b in enumerate(seq):
        remove = np.concatenate([dims[a] for a in b])
        keep = np.ones(X.shape[1], bool)
        keep[remove] = False
        # Compact sample to prevent copying the whole full-width data matrix.
        pos = np.r_[rr, dd, ee]
        z = X[np.ix_(pos, np.flatnonzero(keep))]
        nr = len(rr)
        nd = len(dd)
        localr = np.arange(nr)
        locald = np.arange(nr, nr + nd)
        locale = np.arange(nr + nd, len(pos))
        sd = block_distance(z, locald, localr)
        se = block_distance(z, locale, localr)
        d = match(sd, y, dd, rr, task, scale)
        e = match(se, y, ee, rr, task, scale)
        good = ~(be[2] | e[2])
        recall = (
            float(np.mean([len(set(a) & set(b)) / 5 for a, b in zip(be[3][good], e[3][good])]))
            if good.sum() >= 20
            else None
        )
        key = f"block {i + 1}: {b[0]}" + (f" (+{len(b) - 1})" if len(b) > 1 else "")
        rows.append(
            {
                "block": key,
                "feature_count": len(b),
                "encoded_removed": len(remove),
                "discovery_delta_loss": float(d[0].mean() - bd[0].mean())
                if target and np.isfinite(d[0]).all() and np.isfinite(bd[0]).all()
                else None,
                "evaluation_delta_loss": float(e[0].mean() - be[0].mean())
                if target and np.isfinite(e[0]).all() and np.isfinite(be[0]).all()
                else None,
                "evaluation_neighbor_recall": recall,
                "untied_coverage": float(good.mean()),
            }
        )
        members.extend({"block": key, "feature": a} for a in b)
    r.table("observed_ablation", pd.DataFrame(rows))
    r.table("ablation_members", pd.DataFrame(members))
    r.add(
        "geometry",
        "observed_ablation",
        "descriptive",
        "review",
        f"Automatically screened {len(seq)} observed blocks by removal from the full representation.",
        {
            "possible_blocks": len(blocks),
            "screened_blocks": len(seq),
            "reference_n": len(rr),
            "discovery_n": len(dd),
            "evaluation_n": len(ee),
        },
        "observed_ablation",
        "ablation_plot",
        "Reference |r|≥0.95 connected components (transitive); largest blocks then discovery marginal scores. "
        "Positive delta means removal worsened local contrast on this fixed scope. Negative delta can reflect "
        "improved metric geometry, not proof of irrelevance. No target: neighbor preservation only.",
    )
