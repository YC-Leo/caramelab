"""Entity learning scope: is statistical structure shared across entities, or local to entities or cohorts?

An entity is the unit that repeats observations (a store, a customer, an author, a publisher, a document source).
Splitting by entity tells you how well partitions imitate cold start; it does not tell you whether one shared
structure, cohort structure, or entity-specific structure is supported. This module measures that, descriptively:

1. coverage and sampling (unit counts and sizes, row-weighted versus entity-balanced summaries);
2. within- versus between-entity heterogeneity of the target, the features and the feature-target relationships;
3. cross-entity shared structure: target agreement of nearest neighbours drawn from the same entity versus
   size-matched pools from other entities, on fixed distances (no predictor is fitted, nothing is ranked);
4. unexplained structure: where neighbour disagreement concentrates, and whether that persists on disjoint rows;
5. a synthesis per regime, with support, magnitude, uncertainty and the next experiment. No score.

Evidence channels, kept separate (no single geometric rule, no predictor is fitted):

* within-entity association: k nearest same-entity rows versus the whole same-entity pool (a matched same-entity
  random control, so entity level or class prior cancels);
* cross-entity transfer: k nearest other-entity rows versus the whole matched other-entity pool;
* entity level / prior: the same-entity pool versus the other-entity pool;
* relationship consistency: per-entity rank association of each selected feature term (numeric feature or
  categorical level) with each target contrast (the target, or one class versus the rest), its direction across
  entities, its heterogeneity beyond sampling error, and verification on discovery rows;
* support: how far other-entity neighbours are compared with same-entity ones.

Pools are as-of (only labels usable at the query's decision time) for time-ordered deployments, and exclude exact
duplicates and same-source rows; matching happens after exclusion. Selection uses reference rows; discovery rows
verify relationships and provide cold-start queries. Evaluation rows and targets are never used here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from .deployment import label_key, nanoseconds
from .geometry import EXACT
from .inference import stable_seed
from .schema import datetime_values, finite, missing, numeric
from .statistics import loss

CATEGORIES = {
    "shared": "shared structure supported (candidate global model)",
    "shared_heterogeneous": "shared structure with meaningful entity heterogeneity (candidate global model with "
    "entity context, cohorts or hierarchical pooling)",
    "localized": "structure localized to entities (candidate local or cohort models, subject to rows per entity)",
    "entity_level_only": "entities differ in target level or class prevalence, with no feature relationship beyond it "
    "(candidate entity context, priors or calibration; not distinct local functions)",
    "insufficient": "insufficient cross-entity support (collect data or abstain)",
    "inconclusive": "inconclusive or conflicting evidence",
}


def _quantiles(x):
    q = np.quantile(x, [0, 0.25, 0.5, 0.75, 1]) if len(x) else [np.nan] * 5
    return dict(zip(("min", "q25", "median", "q75", "max"), map(float, q)))


def _gini(x):
    x = np.sort(np.asarray(x, float))
    if not len(x) or x.sum() == 0:
        return np.nan
    i = np.arange(1, len(x) + 1)
    return float((2 * i - len(x) - 1).dot(x) / (len(x) * x.sum()))


def _entropy(counts):
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def _mm_entropy(counts):
    """Miller-Madow bias-corrected entropy (bits)."""
    n = counts.sum()
    k = (counts > 0).sum()
    return _entropy(counts) + (k - 1) / (2 * n * np.log(2)) if n else np.nan


def _boot_ci(values, reps, rng, stat=np.mean):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return (np.nan, np.nan)
    draws = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(reps)]
    return tuple(float(v) for v in np.quantile(draws, [0.025, 0.975]))


def _within_rank_corr(x, y, ent, min_rows):
    """Per-entity Spearman correlation via within-entity ranks (vectorized over entities)."""
    d = pd.DataFrame({"x": x, "y": y, "e": ent})
    d = d[d.groupby("e").x.transform("size") >= min_rows]
    if d.empty:
        return pd.Series(dtype=float)
    g = d.groupby("e")
    d["rx"] = g.x.rank()
    d["ry"] = g.y.rank()
    d["rx"] -= d.groupby("e").rx.transform("mean")
    d["ry"] -= d.groupby("e").ry.transform("mean")
    num = (d.rx * d.ry).groupby(d.e).sum()
    den = np.sqrt((d.rx**2).groupby(d.e).sum() * (d.ry**2).groupby(d.e).sum())
    return (num / den.replace(0, np.nan)).dropna()


def _eta(x, g):
    d = pd.DataFrame({"x": x, "g": g})
    tot = ((d.x - d.x.mean()) ** 2).sum()
    if tot <= 0:
        return np.nan
    m = d.groupby("g").x.agg(["mean", "size"])
    return float((m["size"] * (m["mean"] - d.x.mean()) ** 2).sum() / tot)


def _icc1(x, g):
    """One-way random-effects ICC(1) with the unbalanced-design average group size; None when undefined."""
    d = pd.DataFrame({"x": x, "g": g})
    s = d.groupby("g").x.agg(["mean", "size", "var"])
    s = s[s["size"] >= 2]
    if len(s) < 2:
        return None
    N, k = s["size"].sum(), len(s)
    grand = (s["mean"] * s["size"]).sum() / N
    msb = (s["size"] * (s["mean"] - grand) ** 2).sum() / (k - 1)
    msw = ((s["size"] - 1) * s["var"]).sum() / (N - k)
    n0 = (N - (s["size"] ** 2).sum() / N) / (k - 1)
    den = msb + (n0 - 1) * msw
    return float((msb - msw) / den) if den > 0 else None


def audit_entity_scope(
    r,
    df,
    cols,
    X,
    valid,
    groups,
    target,
    task,
    entity,
    decision,
    label_time,
    deployment,
    cfg,
    budget,
    source=None,
    serial=False,
    entity_caveat=None,
):
    rng = np.random.default_rng(stable_seed(budget.seed, "entity-scope"))
    a, b, c = groups
    ent = df[entity].astype("string").to_numpy()
    has_target = target is not None and task in ("regression", "classification")
    if has_target:
        ym = np.asarray(missing(df[target]))
        y = finite(df[target]) if task == "regression" else df[target].astype("string").to_numpy()
    # ----------------------------------------------------------------------------------------- 1. coverage
    rows = []
    for name, idx in zip(("reference", "discovery", "evaluation"), groups):
        sizes = pd.Series(ent[idx]).value_counts()
        row = {
            "partition": name,
            "rows": len(idx),
            "entities": len(sizes),
            "singleton_entities": int((sizes == 1).sum()),
            f"entities_with_{cfg.min_rows}_plus_rows": int((sizes >= cfg.min_rows).sum()),
            "size_gini": _gini(sizes.to_numpy()),
            **{f"rows_per_entity_{k}": v for k, v in _quantiles(sizes.to_numpy()).items()},
        }
        if has_target:
            keep = idx[~ym[idx]]
            if task == "regression":
                row["target_mean_row_weighted"] = float(np.mean(y[keep])) if len(keep) else np.nan
                per = pd.Series(y[keep]).groupby(ent[keep]).mean()
                row["target_mean_entity_balanced"] = float(per.mean()) if len(per) else np.nan
            else:
                per = pd.Series(y[keep]).groupby(ent[keep]).nunique()
                row["classes_per_entity_median"] = float(per.median()) if len(per) else np.nan
        rows.append(row)
    cov = pd.DataFrame(rows)
    r.table("entity_coverage", cov)
    ref_ok = int(cov.iloc[0][f"entities_with_{cfg.min_rows}_plus_rows"])
    powered = ref_ok >= cfg.min_entities
    known = float(pd.Series(ent[c]).isin(set(ent[a])).mean()) if len(c) else np.nan
    r.add(
        "entity_scope",
        "coverage",
        "measured",
        "info" if powered else "review",
        f"{int(cov.entities.iloc[0]):,} reference entities ({ref_ok:,} with at least {cfg.min_rows} rows); "
        f"{known:.0%} of evaluation rows belong to entities seen in reference.",
        {
            "reference_entities": int(cov.entities.iloc[0]),
            "entities_with_min_rows": ref_ok,
            "min_rows": cfg.min_rows,
            "min_entities": cfg.min_entities,
            "powered": powered,
            "evaluation_rows_known_entity": known,
            "deployment": deployment,
        },
        "entity_coverage",
        "entity_size_plot",
        "Row-weighted and entity-balanced summaries can differ when large entities dominate. Fewer than "
        f"{cfg.min_entities} entities with {cfg.min_rows}+ rows leaves cross-entity comparisons underpowered.",
    )
    # ----------------------------------------------------------------------------------------- 2. heterogeneity
    # Shares use reference rows of entities with at least min_rows rows: with one or two rows per entity, the
    # between-entity share is close to 1 for any variable, so small entities would make every feature look like an
    # entity proxy. The null expectation (G - 1) / (N - 1) of the share under no entity effect is reported, and a
    # proxy needs a bias-adjusted share of at least 0.9.
    sizes_ref = pd.Series(ent[a]).value_counts()
    ref = a[pd.Series(ent[a]).isin(sizes_ref[sizes_ref >= cfg.min_rows].index).to_numpy()]
    het = []
    num_cols = [n for n in cols if numeric(df[n])]

    def _null_share(keep):
        G, N = len(np.unique(ent[keep])), len(keep)
        return (G - 1) / (N - 1) if N > 1 else np.nan

    def _adjusted(share, e0):
        return (share - e0) / (1 - e0) if np.isfinite(share) and np.isfinite(e0) and e0 < 1 else np.nan

    for n in num_cols:
        x = finite(df[n])
        keep = ref[np.isfinite(x[ref])]
        if len(keep) < 30 or len(np.unique(ent[keep])) < 2 or np.nanstd(x[keep]) == 0:
            continue
        share, e0 = _eta(x[keep], ent[keep]), _null_share(keep)
        het.append(
            {
                "variable": n,
                "kind": "feature",
                "between_entity_share": share,
                "null_expectation": e0,
                "adjusted_share": _adjusted(share, e0),
                "icc1": _icc1(x[keep], ent[keep]),
            }
        )
    proxies = [
        h["variable"]
        for h in het
        if len(np.unique(ent[ref])) >= cfg.min_entities
        and np.isfinite(h["adjusted_share"])
        and h["adjusted_share"] >= 0.9
    ]
    target_row = None
    if has_target:
        keep = ref[~ym[ref]]
        if task == "regression":
            share, e0 = _eta(y[keep], ent[keep]), _null_share(keep)
            target_row = {
                "variable": target,
                "kind": "target",
                "between_entity_share": share,
                "null_expectation": e0,
                "adjusted_share": _adjusted(share, e0),
                "icc1": _icc1(y[keep], ent[keep]),
            }
        else:
            tab = pd.crosstab(ent[keep], y[keep]).to_numpy()
            hy = _mm_entropy(tab.sum(0))
            hyx = sum(t.sum() / tab.sum() * _mm_entropy(t) for t in tab)
            null = []
            for _ in range(cfg.null_reps):
                sh = rng.permutation(y[keep])
                tt = pd.crosstab(ent[keep], sh).to_numpy()
                null.append(hy - sum(t.sum() / tt.sum() * _mm_entropy(t) for t in tt))
            target_row = {
                "variable": target,
                "kind": "target",
                "between_entity_share": (hy - hyx) / hy if hy > 0 else np.nan,
                "icc1": None,
                "information_bits": hy - hyx,
                "information_bits_shuffled_labels_q95": float(np.quantile(null, 0.95)) if null else np.nan,
            }
        het.insert(0, target_row)
    het = pd.DataFrame(het)
    r.table("entity_heterogeneity", het)
    rel, terms = _relationships(df, cols, a, b, y, ym, ent, task, cfg, budget, rng) if has_target else (None, [])
    rel = rel if rel is not None else pd.DataFrame()
    r.table("entity_relationships", rel)
    reversals = int(rel.simpson_reversal.sum()) if len(rel) else 0
    r.add(
        "entity_scope",
        "heterogeneity",
        "descriptive" if len(het) else "inconclusive",
        "review" if reversals or proxies else "info",
        (
            f"Between-entity share of target variation {target_row['between_entity_share']:.2f}; "
            if target_row is not None and np.isfinite(target_row["between_entity_share"])
            else ""
        )
        + f"{reversals} pooled-versus-within direction reversal(s); {len(proxies)} entity-proxy feature(s).",
        {
            "target_between_entity_share": None if target_row is None else target_row["between_entity_share"],
            "target_icc1": None if target_row is None else target_row["icc1"],
            "direction_reversals": reversals,
            "entity_proxy_features": proxies[:20],
            "relationships_compared": len(rel),
            "relationship_selection": "terms ranked by entity-balanced mean |within-entity Spearman| on reference "
            "rows; verified on discovery rows",
        },
        "entity_heterogeneity",
        "entity_heterogeneity_plot",
        "Between-entity shares are descriptive variance or information decompositions on reference rows; ICC(1) "
        "assumes a one-way random-effects design. A feature that nearly identifies the entity is a proxy: it can "
        "carry entity level rather than behaviour, but correlation with the entity is not proof of leakage. A "
        "reversal means the pooled association and the typical within-entity association point in opposite "
        "directions (Simpson's paradox); one pooled model may then mislead.",
    )
    if len(rel):
        r.add(
            "entity_scope",
            "relationship_consistency",
            "descriptive",
            "review" if (rel.state == "conflicting").any() else "info",
            _relationship_summary(rel),
            {
                "terms": len(rel),
                "consistent": int((rel.state == "consistent").sum()),
                "conflicting": int((rel.state == "conflicting").sum()),
                "verified_on_discovery": int(sum(_flag(v) is True for v in rel.verified)),
                "measure": "within-entity Spearman per (feature term, target contrast); Fisher-z significance per "
                "entity (two-sided 5%), heterogeneity I2 of within-entity slopes (regression) or Fisher-z values",
            },
            "entity_relationships",
            "entity_relationship_plot",
            "Consistent: the entity-median association has an interval excluding 0 (|median| >= 0.1), at least 80% of "
            "entities share its sign and at most 10% "
            "of entities are significantly opposite; conflicting: at least 20% of entities are significantly positive "
            "and at least 20% significantly negative. Selection is on reference rows, so selected terms are verified "
            "on discovery rows. Rank association is not a fitted model and does not prove a causal relationship.",
        )
    if not has_target:
        _unsupervised_scope(r, X, valid, a, ent, cfg, budget, rng)
        return
    asof = deployment in ("future", "known_entity_future", "new_entity_future") and decision is not None
    t = key = None
    if asof:
        t = nanoseconds(datetime_values(df[decision], decision)).astype(np.int64)
        key = label_key(df, decision, label_time)
    shared = _shared_structure(r, X, valid, a, y, ym, ent, task, t, key, asof, source, cfg, budget, rng)
    cold = (
        _cold_start(r, X, valid, a, b, y, ym, ent, task, t, key, asof, source, shared, cfg, budget, rng)
        if shared is not None
        else None
    )
    dependent = bool(decision) or bool(serial) or source is not None
    _synthesis(r, shared, cold, rel, powered, reversals, proxies, deployment, cfg, task, dependent, entity_caveat)


# ------------------------------------------------------------------------------------------------ relationships
def _fisher(rv, n):
    """Fisher z of a Spearman correlation and its standard error (Fieller-Hartley-Pearson 1.06 factor)."""
    z = np.arctanh(np.clip(rv, -0.9999, 0.9999))
    return z, np.sqrt(1.06 / np.maximum(n - 3, 1))


def _i2(est, se):
    """Inverse-variance heterogeneity I2 (0 to 1) of per-entity estimates; NaN when undefined."""
    ok = np.isfinite(est) & np.isfinite(se) & (se > 0)
    est, se = est[ok], se[ok]
    if len(est) < 3:
        return np.nan
    w = 1 / se**2
    mu = (w * est).sum() / w.sum()
    q = float((w * (est - mu) ** 2).sum())
    return max(0.0, (q - (len(est) - 1)) / q) if q > 0 else 0.0


def _terms(df, cols, keep, max_levels=5):
    """Feature terms: numeric columns, and indicators of the most frequent levels of categorical columns."""
    out = []
    for n in cols:
        if numeric(df[n]):
            out.append((n, n, "numeric", finite(df[n])))
            continue
        v = df[n].astype("string")
        levels = v.iloc[keep].value_counts()
        if len(levels) < 2:
            continue
        for lev in levels.index[: min(max_levels, len(levels) - 1)]:
            x = np.array((v == lev).astype(float), dtype=float)  # writable copy
            x[v.isna().to_numpy()] = np.nan
            out.append((f"{n} = {lev}", n, "level", x))
    return out


def _contrasts(y, keep, task, max_classes=10):
    if task == "regression":
        return [("target", y.astype(float))]
    classes = pd.Series(y[keep]).value_counts()
    classes = classes[classes >= 5]
    if len(classes) < 2:
        return []
    chosen = classes.index[1:2] if len(classes) == 2 else classes.index[:max_classes]  # binary: one contrast
    return [(f"class {c} vs rest", (y == c).astype(float)) for c in chosen]


def _within_spearman(V, yv, e, min_rows):
    """Per-entity Spearman of each column of V with yv (entities with min_rows complete rows). Returns (r, n)."""
    d = pd.DataFrame(V)
    cols = list(d.columns)
    d["_y"], d["_e"] = yv, e
    d = d[d.groupby("_e")["_y"].transform("size") >= min_rows]
    if d.empty:
        return pd.DataFrame(columns=cols), pd.Series(dtype=float)
    g = d.groupby("_e")
    rk = g[cols + ["_y"]].rank()
    rk = rk - rk.groupby(d["_e"]).transform("mean")
    ry = rk.pop("_y")
    num = rk.mul(ry, axis=0).groupby(d["_e"]).sum()
    den = np.sqrt((rk**2).groupby(d["_e"]).sum().mul((ry**2).groupby(d["_e"]).sum(), axis=0))
    return num / den.replace(0, np.nan), g.size().astype(float)


def _slopes(x, yv, e, min_rows):
    """Per-entity least-squares slope of yv on x and its standard error (descriptive; nothing is predicted)."""
    d = pd.DataFrame({"x": x, "y": yv, "e": e}).dropna()
    d = d[d.groupby("e").x.transform("size") >= min_rows]
    if d.empty:
        return np.array([]), np.array([])
    d["dx"] = d.x - d.groupby("e").x.transform("mean")
    d["dy"] = d.y - d.groupby("e").y.transform("mean")
    g = d.groupby("e")
    sxx, sxy, syy, n = (
        (d.dx**2).groupby(d.e).sum(),
        (d.dx * d.dy).groupby(d.e).sum(),
        (d.dy**2).groupby(d.e).sum(),
        g.size(),
    )
    ok = (sxx > 0) & (n > 2)
    b = sxy[ok] / sxx[ok]
    resid = (syy[ok] - b * sxy[ok]).clip(lower=0)
    se = np.sqrt(resid / (n[ok] - 2) / sxx[ok])
    return b.to_numpy(), se.to_numpy()


def _boot_median(values, reps, rng):
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(values), (reps, len(values)))
    return tuple(float(v) for v in np.quantile(np.median(values[idx], axis=1), [0.025, 0.975]))


def _relationships(df, cols, a, b, y, ym, ent, task, cfg, budget, rng):
    keep = a[~ym[a]]
    if len(keep) < 30:
        return None, []
    contrasts = _contrasts(y, keep, task)
    terms = _terms(df, cols, keep)
    if not contrasts or not terms:
        return None, []
    # Bounded work: reference rows x terms in the rank matrix.
    cap = max(30, int(budget.max_bytes // max(8 * 4 * (len(terms) + 2), 1)))
    if len(keep) > cap:
        keep = np.sort(rng.choice(keep, cap, replace=False))
    V = np.column_stack([t[3][keep] for t in terms])
    scored = []
    for ci, (_, cy) in enumerate(contrasts):
        rmat, _ = _within_spearman(V, cy[keep], ent[keep], cfg.min_rows)
        score = rmat.abs().mean() if len(rmat) else pd.Series(dtype=float)
        for j, s_ in score.items():
            if np.isfinite(s_):
                scored.append((float(s_), ci, j))
    scored.sort(key=lambda z: (-z[0], z[1], z[2]))
    disc = b[~ym[b]]
    rows = []
    for _, ci, j in scored[: cfg.top_features]:
        cname, cy = contrasts[ci]
        tname, feature, kind, x = terms[j]
        ok = np.isfinite(x[keep]) & np.isfinite(cy[keep])
        kk = keep[ok]
        rr, nn = _within_spearman(x[kk][:, None], cy[kk], ent[kk], cfg.min_rows)
        rv = rr.iloc[:, 0].to_numpy() if len(rr) else np.array([])
        nv = nn.reindex(rr.index).to_numpy() if len(rr) else np.array([])
        fin = np.isfinite(rv)
        rv, nv = rv[fin], nv[fin]
        if len(rv) < 2:
            continue
        z, se = _fisher(rv, nv)
        pooled = float(pd.Series(x[kk]).corr(pd.Series(cy[kk]), method="spearman"))
        med = float(np.median(rv))
        lo, hi = _boot_median(rv, cfg.bootstrap_reps, rng) if len(rv) >= cfg.min_entities else (np.nan, np.nan)
        pos, neg = float(np.mean(z / se > 1.96)), float(np.mean(z / se < -1.96))
        sign = np.sign(med) if med != 0 else 1.0
        opposite = neg if sign > 0 else pos
        same = float(np.mean(np.sign(rv) == sign))
        if task == "regression" and kind == "numeric":
            bs, bse = _slopes(x[kk], cy[kk], ent[kk], cfg.min_rows)
            i2, i2_kind = _i2(bs, bse), "slope"
        else:
            i2, i2_kind = _i2(z, se), "fisher_z"
        if np.isfinite(lo) and pos >= 0.2 and neg >= 0.2:
            state = "conflicting"
        elif np.isfinite(lo) and (lo > 0 or hi < 0) and abs(med) >= 0.1 and opposite <= 0.1 and same >= 0.8:
            state = "consistent"
        else:
            state = "none"
        # Between-entity alignment: do entity means follow the same direction (level differences explained)?
        em = pd.DataFrame({"x": x[kk], "y": cy[kk], "e": ent[kk]}).groupby("e").agg(["mean", "size"])
        em = em[em[("x", "size")] >= cfg.min_rows]
        between = (
            float(pd.Series(em[("x", "mean")]).corr(pd.Series(em[("y", "mean")]), method="spearman"))
            if len(em) >= 3
            else np.nan
        )
        # Independent verification on discovery rows (later rows of known entities, or unseen entities).
        # A consistent direction is verified when the discovery median keeps its sign (interval excluding 0); a conflict
        # is verified when at least 20% of discovery entities are significantly positive and 20% significantly negative.
        dok = disc[np.isfinite(x[disc]) & np.isfinite(cy[disc])]
        dr, dn = _within_spearman(x[dok][:, None], cy[dok], ent[dok], cfg.min_rows)
        dser = dr.iloc[:, 0] if len(dr) else pd.Series(dtype=float)
        dv = dser.dropna().to_numpy()
        dlo, dhi = _boot_median(dv, cfg.bootstrap_reps, rng) if len(dv) >= cfg.min_entities else (np.nan, np.nan)
        verified = None
        if np.isfinite(dlo):
            if state == "conflicting":
                dz, dse = _fisher(dv, dn.reindex(dser.dropna().index).to_numpy())
                verified = bool(np.mean(dz / dse > 1.96) >= 0.2 and np.mean(dz / dse < -1.96) >= 0.2)
            else:
                verified = bool((dlo > 0 and sign > 0) or (dhi < 0 and sign < 0))
        rows.append(
            {
                "feature": tname,
                "source_column": feature,
                "term": kind,
                "contrast": cname,
                "pooled_spearman": pooled,
                "entities": len(rv),
                "within_median": med,
                "within_median_ci_low": lo,
                "within_median_ci_high": hi,
                "within_iqr": float(np.quantile(rv, 0.75) - np.quantile(rv, 0.25)),
                "same_sign_fraction": same,
                "significant_positive_fraction": pos,
                "significant_negative_fraction": neg,
                "heterogeneity_i2": i2,
                "heterogeneity_measure": i2_kind,
                "between_entity_spearman": between,
                "discovery_entities": len(dv),
                "discovery_median": float(np.median(dv)) if len(dv) else np.nan,
                "verified": verified,
                "state": state,
                "simpson_reversal": bool(
                    np.isfinite(med) and abs(pooled) >= 0.1 and abs(med) >= 0.1 and np.sign(med) != np.sign(pooled)
                ),
            }
        )
    return pd.DataFrame(rows), terms


def _relationship_summary(rel):
    c = rel[rel.state == "consistent"]
    k = rel[rel.state == "conflicting"]
    parts = []
    if len(c):
        top = c.iloc[0]
        ver = {True: "verified on discovery rows", False: "not confirmed on discovery rows", None: "not verifiable"}[
            _flag(top.verified)
        ]
        parts.append(
            f"{len(c)} term(s) with a consistent within-entity direction; strongest {top.feature} ({top.contrast}): "
            f"median {top.within_median:+.2f} across {top.entities} entities, {top.same_sign_fraction:.0%} same "
            f"sign, {ver}"
        )
    if len(k):
        top = k.iloc[0]
        parts.append(
            f"{len(k)} term(s) with conflicting directions; {top.feature}: {top.significant_positive_fraction:.0%} "
            f"of entities significantly positive, {top.significant_negative_fraction:.0%} significantly negative"
        )
    return ("; ".join(parts) or f"No consistent or conflicting within-entity relationship among {len(rel)} terms") + "."


# ------------------------------------------------------------------------------------------------ neighbour channels
def _independent(q, pool, d, source):
    drop = d <= EXACT
    if source is not None and source[q] >= 0:
        drop |= source[pool] == source[q]
    return pool[~drop], d[~drop]


def _entity_ci(values, cfg, rng):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return _boot_ci(v, cfg.bootstrap_reps, rng) if len(v) >= cfg.min_entities else (np.nan, np.nan)


class _Levels:
    """Entity target sums and counts over reference rows whose labels are usable at a decision time.

    Without a decision time (exchangeable or entity deployments) all reference labels count. With one, only rows with
    ``key <= t`` count, so an as-of comparison never uses a label from the query's future.
    """

    def __init__(self, ref, ent, y, key):
        codes, self.uniques = pd.factorize(ent[ref])
        self.index = {u: i for i, u in enumerate(self.uniques)}
        self.asof = key is not None
        if not self.asof:
            self.sum = np.bincount(codes, y[ref], len(self.uniques))
            self.n = np.bincount(codes, minlength=len(self.uniques)).astype(float)
            return
        k = key[ref]
        self.ukeys = np.unique(k)
        rank = np.searchsorted(self.ukeys, k) + 1
        self.width = len(self.ukeys) + 2
        comp = codes.astype(np.int64) * self.width + rank
        o = np.argsort(comp, kind="stable")
        self.comp = comp[o]
        self.cum = np.r_[0.0, np.cumsum(y[ref][o])]

    def at(self, rows_ent, t=None):
        c = np.array([self.index.get(v, -1) for v in rows_ent])
        out_s, out_n = np.zeros(len(c)), np.zeros(len(c))
        ok = c >= 0
        if not self.asof:
            out_s[ok], out_n[ok] = self.sum[c[ok]], self.n[c[ok]]
            return out_s, out_n
        tr = np.searchsorted(self.ukeys, t, side="right")  # keys usable at t have rank <= tr
        lo = np.searchsorted(self.comp, c[ok].astype(np.int64) * self.width, side="right")
        hi = np.searchsorted(self.comp, c[ok].astype(np.int64) * self.width + tr, side="right")
        out_s[ok], out_n[ok] = self.cum[hi] - self.cum[lo], (hi - lo).astype(float)
        return out_s, out_n


def _shared_structure(r, X, valid, a, y, ym, ent, task, t, key, asof, source, cfg, budget, rng):
    ref = a[valid[a] & ~ym[a]]
    scale = float(np.std(y[ref])) if task == "regression" and len(ref) else 1.0
    if task == "regression" and not (np.isfinite(scale) and scale > 1e-12):
        r.add("entity_scope", "shared_structure", "inconclusive", "info", "Reference target has no variation.")
        return None
    ref_ent = ent[ref]
    # Regression transfer compares level-free targets: each row minus its own entity's level, estimated leave-one-out
    # from labels usable at the query's decision time (so entity level differences do not mask a shared relationship).
    levels = _Levels(ref, ent, y, key if asof else None) if task == "regression" else None
    sizes = pd.Series(ref_ent).value_counts()
    eligible = sizes[sizes >= cfg.min_rows + 1].index.to_numpy()
    if len(eligible) > cfg.max_entities:  # deterministic size-stratified sample of entities
        order = sizes[eligible].sort_values(kind="stable").index.to_numpy()
        eligible = order[np.linspace(0, len(order) - 1, cfg.max_entities).round().astype(int)]
    k = cfg.neighbors
    per_query_bytes = 8 * (2 * cfg.max_pool) * (X.shape[1] + 4)
    max_q = int(min(cfg.queries_per_entity * len(eligible), budget.max_bytes // max(per_query_bytes, 1)))
    rows = []
    checked = violating = unmatched = excluded = 0
    for e in eligible:
        members = ref[ref_ent == e]
        for q in rng.choice(members, min(cfg.queries_per_entity, len(members)), replace=False):
            if len(rows) >= max_q:
                break
            ok = ref != q
            if asof:
                ok &= key[ref] <= t[q]  # only labels usable at the query's decision time
            same = ref_ent == e
            within, cross = ref[ok & same], ref[ok & ~same]
            if len(within) <= k or len(cross) <= k:
                unmatched += 1
                continue
            within = rng.choice(within, min(len(within), cfg.max_pool), replace=False)
            cross = rng.choice(cross, min(len(cross), cfg.max_pool), replace=False)
            dw0, dc0 = cdist(X[[q]], X[within])[0], cdist(X[[q]], X[cross])[0]
            within, dw = _independent(q, within, dw0, source)
            cross, dc = _independent(q, cross, dc0, source)
            excluded += (len(dw0) - len(dw)) + (len(dc0) - len(dc))
            m = min(len(within), len(cross))  # match pool sizes after exclusion
            if m <= k:
                unmatched += 1
                continue
            iw = rng.choice(len(within), m, replace=False) if len(within) > m else np.arange(m)
            ic = rng.choice(len(cross), m, replace=False) if len(cross) > m else np.arange(m)
            within, dw, cross, dc = within[iw], dw[iw], cross[ic], dc[ic]
            if asof:
                used = np.r_[within, cross]
                checked += len(used)
                violating += int((key[used] > t[q]).sum())
            oc = np.argsort(dc, kind="stable")
            nw = within[np.argsort(dw, kind="stable")[:k]]
            nc = cross[oc[:k]]
            qq = np.array([q])
            if levels is not None:
                tq = t[q] if asof else None
                sq, nq = levels.at(ent[[q]], tq)
                den = nq[0] - (0 if asof else 1)
                if den < 1:  # no usable label of the query's own entity: its level is unknown
                    unmatched += 1
                    continue
                lq = (sq[0] - (0 if asof else y[q])) / den  # query's own label excluded
                sc, ncnt = levels.at(ent[cross], tq)
                lc = (sc - y[cross]) / np.where(ncnt > 1, ncnt - 1, np.nan)  # leave-one-out level of each cross row
                yc = y[cross] - lc
                rc = 0.5 * (((y[q] - lq) - yc) / scale) ** 2
                if not np.isfinite(rc[oc[:k]]).all():
                    unmatched += 1
                    continue
                lck, lca = float(rc[oc[:k]].mean()), float(np.nanmean(rc))
            else:
                lck = float(loss(y, qq, nc[None, :], task, scale).mean())
                lca = float(loss(y, qq, cross[None, :], task, scale).mean())
            rows.append(
                dict(
                    entity=e,
                    query=int(q),
                    pool=m,
                    loss_within_neighbours=float(loss(y, qq, nw[None, :], task, scale).mean()),
                    loss_within_all=float(loss(y, qq, within[None, :], task, scale).mean()),
                    loss_cross_neighbours=lck,
                    loss_cross_all=lca,
                    loss_cross_neighbours_raw=float(loss(y, qq, nc[None, :], task, scale).mean()),
                    loss_cross_all_raw=float(loss(y, qq, cross[None, :], task, scale).mean()),
                    distance_within=float(np.sort(dw)[:k].mean()),
                    distance_cross=float(np.sort(dc)[:k].mean()),
                )
            )
    q = pd.DataFrame(rows)
    panel = {"queries_matched": len(q), "queries_unmatched": unmatched, "pool_rows_excluded_as_dependent": excluded}
    if len(q) < 30 or q.entity.nunique() < 2:
        r.add(
            "entity_scope",
            "shared_structure",
            "inconclusive",
            "review",
            "Too few entities with enough independent reference rows for matched within/cross comparisons.",
            {"queries": len(q), "entities": int(q.entity.nunique()) if len(q) else 0, **panel},
        )
        return None
    s = q.groupby("entity").agg(
        wk=("loss_within_neighbours", "sum"),
        wa=("loss_within_all", "sum"),
        ck=("loss_cross_neighbours", "sum"),
        ca=("loss_cross_all", "sum"),
        cr=("loss_cross_all_raw", "sum"),
        ckr=("loss_cross_neighbours_raw", "sum"),
        dist_w=("distance_within", "mean"),
        dist_c=("distance_cross", "mean"),
        queries=("query", "size"),
        pool=("pool", "median"),
    )

    def ratio(num, den):
        return 1 - num / den.where(den > 1e-12)

    per = pd.DataFrame(
        {
            "within_association": ratio(s.wk, s.wa),
            "cross_transfer": ratio(s.ck, s.ca),
            "entity_level": ratio(s.wa, s.cr),
            "cross_transfer_raw": ratio(s.ckr, s.cr),
            "dist_w": s.dist_w,
            "dist_c": s.dist_c,
            "queries": s.queries,
            "pool": s.pool,
        }
    )
    per["within_minus_cross"] = per.within_association - per.cross_transfer
    quantities = ["within_association", "cross_transfer", "within_minus_cross", "entity_level", "cross_transfer_raw"]
    # Powered when enough entities support the panel; within association is undefined for an entity whose labels do
    # not vary (then entity identity explains everything), which is evidence, not missing support.
    enough = int(per.entity_level.notna().sum()) >= cfg.min_entities
    summary = {c: (float(per[c].mean()), *_entity_ci(per[c], cfg, rng)) for c in quantities}
    support = float(per.dist_c.median() / per.dist_w.median()) if per.dist_w.median() > 0 else np.nan
    r.table("entity_cross_queries", q)
    r.table(
        "entity_shared_structure",
        pd.DataFrame(
            [
                {"quantity": c, "entity_balanced_mean": m, "ci_low": lo, "ci_high": hi}
                for c, (m, lo, hi) in summary.items()
            ]
        ),
    )
    r.table(
        "entity_discordance",
        per.reset_index().rename(columns={"index": "entity"}).sort_values("within_association", kind="stable"),
    )
    metrics = {
        "queries": len(q),
        "entities": len(per),
        "neighbors": k,
        "pool": "size-matched after excluding exact duplicates and same-source rows; random-pool baselines on both sides",
        **{f"{c}_mean": v[0] for c, v in summary.items()},
        **{f"{c}_ci": [v[1], v[2]] for c, v in summary.items()},
        "cross_to_within_distance_ratio": support,
        "interval": "entity bootstrap percentile, conditional on the sampled reference pools"
        if enough
        else "not computed (too few entities)",
        "time_order_respected": (violating == 0) if asof else None,
        "as_of_pairs_checked": checked if asof else None,
        "as_of_pairs_violating": violating if asof else None,
        **panel,
    }
    A, B, P = summary["within_association"], summary["cross_transfer"], summary["entity_level"]
    r.add(
        "entity_scope",
        "shared_structure",
        "descriptive",
        "info",
        f"Within entities, nearest neighbours reduce target disagreement by {A[0]:.2f} relative to random same-entity "
        f"rows; across entities by {B[0]:.2f} relative to random other-entity rows; entity identity alone by "
        f"{P[0]:.2f} (entity-balanced means).",
        metrics,
        "entity_shared_structure",
        "entity_gain_plot",
        "Each gain is 1 - (disagreement with k nearest rows) / (disagreement with the whole matched pool), on fixed "
        "reference-standardized distances; no predictor is fitted. Same-entity random rows are the control for local "
        "association, so entity level or class prior does not count as a relationship. Pools are reference rows, "
        "exclude the query, exact duplicates and same-source rows, and (time-ordered deployments) any row whose label "
        "is not usable at the query's decision time. Weak neighbour agreement can reflect a representation dominated "
        "by irrelevant columns, not the absence of a relationship.",
    )
    return {
        "summary": summary,
        "support": support,
        "enough": enough,
        "entities": len(per),
        "pool": float(per.pool.median()),
        "dist_c": float(per.dist_c.median()),
        "excluded": excluded,
        "constant_entities": int(per.within_association.isna().sum()),
    }


def _cold_start(r, X, valid, a, b, y, ym, ent, task, t, key, asof, source, shared, cfg, budget, rng):
    """Unseen discovery entities matched against reference rows with the same k and pool size as the known panel."""
    ref = a[valid[a] & ~ym[a]]
    known = set(ent[ref])
    disc = b[valid[b] & ~ym[b] & ~pd.Series(ent[b]).isin(known).to_numpy()]
    if len(disc) < 30:
        return None
    scale = float(np.std(y[ref])) if task == "regression" else 1.0
    k, m = cfg.neighbors, max(cfg.neighbors + 1, int(round(shared["pool"])))
    units = pd.Series(ent[disc]).value_counts()
    units = units[units >= 1].index.to_numpy()
    if len(units) > cfg.max_entities:
        units = rng.choice(units, cfg.max_entities, replace=False)
    max_q = int(budget.max_bytes // max(8 * 2 * m * (X.shape[1] + 4), 1))
    rows = []
    unmatched = 0
    for e in units:
        members = disc[ent[disc] == e]
        for q in rng.choice(members, min(cfg.queries_per_entity, len(members)), replace=False):
            if len(rows) >= max_q:
                break
            pool = ref[key[ref] <= t[q]] if asof else ref
            if len(pool) <= k:
                unmatched += 1
                continue
            pool = rng.choice(pool, min(len(pool), 2 * m), replace=False)
            pool, d = _independent(q, pool, cdist(X[[q]], X[pool])[0], source)
            if len(pool) <= k:
                unmatched += 1
                continue
            pool, d = pool[:m], d[:m]  # same pool size as the known-entity panel
            nn = pool[np.argsort(d, kind="stable")[:k]]
            qq = np.array([q])
            rows.append(
                dict(
                    entity=e,
                    k=float(loss(y, qq, nn[None, :], task, scale).mean()),
                    all=float(loss(y, qq, pool[None, :], task, scale).mean()),
                    dist=float(np.sort(d)[:k].mean()),
                )
            )
    c = pd.DataFrame(rows)
    if c.empty:
        return None
    s = c.groupby("entity").agg(k=("k", "sum"), all=("all", "sum"), dist=("dist", "mean"))
    per = 1 - s.k / s["all"].where(s["all"] > 1e-12)
    lo, hi = _entity_ci(per, cfg, rng)
    return {
        "queries": len(c),
        "entities": int(per.notna().sum()),
        "queries_unmatched": unmatched,
        "pool": m,
        "cold_transfer_mean": float(per.mean()),
        "cold_transfer_ci": [lo, hi],
        "interval": "entity bootstrap percentile over unseen entities, conditional on the sampled reference pools"
        if np.isfinite(lo)
        else "not computed (fewer than min_entities unseen entities)",
        "distance_ratio_to_known_cross": float(s.dist.median() / shared["dist_c"]) if shared["dist_c"] > 0 else np.nan,
    }


def _unsupervised_scope(r, X, valid, a, ent, cfg, budget, rng):
    ref = a[valid[a]]
    sizes = pd.Series(ent[ref]).value_counts()
    eligible = sizes[sizes > cfg.neighbors].index.to_numpy()[: cfg.max_entities]
    per_query_bytes = 8 * (2 * cfg.max_pool) * (X.shape[1] + 2)
    max_q = int(min(cfg.queries_per_entity * len(eligible), budget.max_bytes // max(per_query_bytes, 1)))
    rows = []
    for e in eligible:
        members = ref[ent[ref] == e]
        others = ref[ent[ref] != e]
        if len(others) < len(members):
            continue
        ctrl = rng.choice(others, min(len(members), cfg.max_pool), replace=False)
        own = rng.choice(members, min(len(members), cfg.max_pool), replace=False)
        for q in rng.choice(members, min(cfg.queries_per_entity, len(members)), replace=False):
            if len(rows) >= max_q:
                break
            dw = cdist(X[[q]], X[own[own != q]])[0]
            dc = cdist(X[[q]], X[ctrl])[0]
            dw, dc = dw[dw > EXACT], dc[dc > EXACT]  # exact duplicates are not neighbours
            if min(len(dw), len(dc)) < cfg.neighbors:
                continue
            rows.append(
                {
                    "entity": e,
                    "distance_within": np.sort(dw)[: cfg.neighbors].mean(),
                    "distance_cross": np.sort(dc)[: cfg.neighbors].mean(),
                }
            )
    t = pd.DataFrame(rows)
    if len(t) < 30:
        r.add("entity_scope", "geometry", "inconclusive", "info", "Too few entities for within/cross geometry.")
        return
    per = t.groupby("entity")[["distance_within", "distance_cross"]].mean()
    ratio = per.distance_cross / per.distance_within.replace(0, np.nan)
    lo, hi = _entity_ci(ratio, cfg, rng)
    r.table("entity_geometry", per.assign(cross_to_within=ratio).reset_index())
    r.add(
        "entity_scope",
        "geometry",
        "descriptive",
        "info",
        f"Nearest neighbours from other entities are {float(ratio.mean()):.2f}x as far as those from the same "
        "entity (entity-balanced mean).",
        {"entities": len(per), "cross_to_within_distance_mean": float(ratio.mean()), "ci": [lo, hi]},
        "entity_geometry",
        None,
        "A ratio near 1 means entities share one feature space; well above 1 means entity-specific regions. This "
        "describes the representation only; without a target it says nothing about predictive structure.",
    )


def _flag(v):
    """True / False / None from an object column that may hold numpy booleans or missing values."""
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else bool(v)


def _relationship_state(rel):
    """Strongest relationship evidence: conflicting > consistent (homogeneous or heterogeneous) > none."""
    if rel is None or not len(rel):
        return "none", None
    usable = rel[rel.verified.map(lambda v: _flag(v) is not False)]  # a term contradicted on discovery rows is not used
    k = usable[usable.state == "conflicting"]
    if len(k):
        return "conflicting", k.iloc[0]
    c = usable[usable.state == "consistent"]
    if len(c):
        top = c.iloc[0]
        het = np.isfinite(top.heterogeneity_i2) and top.heterogeneity_i2 >= 0.75
        return ("consistent_heterogeneous" if het else "consistent"), top
    return "none", None


def _geometry_state(S, m, task):
    A, B, D = S["within_association"], S["cross_transfer"], S["within_minus_cross"]
    P = S["entity_level"]
    if not all(np.isfinite(v) for v in (*A[1:], *B[1:], *D[1:])):
        return "unresolved"
    if A[2] <= m and B[2] <= m:
        return "weak"  # neither side clearly above the margin
    if D[1] >= -m and D[2] <= m and B[1] > m:
        return "equivalent"  # interval of the difference wholly inside the margin, transfer clearly positive
    if A[1] > m and D[1] > m:
        if task == "classification" and np.isfinite(P[1]) and P[1] > m:
            return "unresolved"  # other entities' class priors differ, so weak transfer can be prior, not function
        return "localized" if B[0] < A[0] / 3 else "partial"
    return "unresolved"


def _synthesis(
    r, shared, cold, rel, powered, reversals, proxies, deployment, cfg, task, dependent=False, entity_caveat=None
):
    m = cfg.local_margin
    rstate, rtop = _relationship_state(rel)
    rows = []
    if shared is None or not powered or not shared["enough"]:
        cat = "insufficient"
        why = "too few entities with enough independent reference rows for matched comparisons with intervals"
        nxt = "collect more rows per entity or more entities; until then treat model scope as untested"
        gstate, level = "unresolved", None
    else:
        S = shared["summary"]
        gstate = _geometry_state(S, m, task)
        P = S["entity_level"]
        level_differs = np.isfinite(P[1]) and P[1] > m
        aligned = (
            rtop is not None
            and np.isfinite(rtop.between_entity_spearman)
            and abs(rtop.between_entity_spearman) >= 0.8
            and np.sign(rtop.between_entity_spearman) == np.sign(rtop.within_median)
        )
        level = level_differs and not aligned  # entity level differences not explained by the shared relationship
        rel_txt = (
            f"{rtop.feature} ({rtop.contrast}) within-entity median {rtop.within_median:+.2f}, "
            f"{rtop.same_sign_fraction:.0%} same sign"
            if rtop is not None
            else ""
        )
        if rstate == "conflicting" and gstate in ("equivalent",):
            cat, why = (
                "inconclusive",
                f"channels conflict: neighbours transfer across entities but {rel_txt} differs in direction",
            )
            nxt = "inspect the conflicting term and entity cohorts before choosing a scope"
        elif rstate.startswith("consistent") and gstate == "localized":
            cat, why = "inconclusive", "channels conflict: consistent directions, but neighbour agreement is local"
            nxt = "check cohorts and the representation before choosing a scope"
        elif rstate == "conflicting" or gstate == "localized":
            cat = "localized"
            why = (
                f"relationship directions conflict across entities ({rel_txt})"
                if rstate == "conflicting"
                else f"other entities reproduce only {S['cross_transfer'][0] / S['within_association'][0]:.0%} of the "
                "within-entity association"
            )
            nxt = "compare local or cohort models against a global baseline; check rows per entity"
        elif (
            rstate == "consistent_heterogeneous"
            or gstate == "partial"
            or ((rstate == "consistent" or gstate == "equivalent") and level)
        ):
            cat = "shared_heterogeneous"
            why = (
                f"a shared direction with entity heterogeneity ({rel_txt})"
                if rstate.startswith("consistent")
                else f"other entities reproduce {S['cross_transfer'][0] / max(S['within_association'][0], 1e-12):.0%} "
                "of the within-entity association"
            ) + ("; entity levels differ beyond the shared relationship" if level else "")
            nxt = "compare a global model with entity context features, cohorts or hierarchical pooling"
        elif rstate == "consistent" or gstate == "equivalent":
            cat = "shared"
            why = (
                "within-entity association transfers across entities (difference interval inside the margin)"
                if gstate == "equivalent"
                else f"a consistent within-entity relationship ({rel_txt})"
            ) + ("; entity level differences follow the same relationship" if level_differs and not level else "")
            nxt = "a pooled (global) model is a reasonable first hypothesis; check entity-level calibration"
        elif level_differs:
            cat = "entity_level_only"
            why = (
                f"entity identity explains {P[0]:.2f} of target disagreement, but features add no association within "
                "or across entities"
            )
            nxt = "prefer entity context, priors or calibration; distinct local functions are not supported"
        elif gstate == "weak" and rstate == "none":
            cat, why = "inconclusive", "no detectable association within or across entities"
            nxt = "check the representation, label quality and whether the target is predictable from these features"
        else:
            cat, why = "inconclusive", "intervals are too wide or overlap the decision margin"
            nxt = "collect more entities or refine the representation before choosing a scope"
    caveats = []
    if shared is not None and np.isfinite(shared["support"]) and shared["support"] > 1.5:
        caveats.append(
            f"other-entity neighbours are {shared['support']:.1f}x as far as same-entity ones (weak covariate overlap: "
            "transfer is extrapolation)"
        )
    if rstate.startswith("consistent") and gstate == "weak":
        caveats.append(
            "neighbour channels are weak while per-feature relationships are consistent: the distance representation "
            "is likely dominated by other columns (representation dilution); check a reference-justified feature "
            "block and validate on held-out entities or rows"
        )
    if shared is not None and shared.get("excluded"):
        caveats.append(
            f"{shared['excluded']:,} pool rows excluded as exact duplicates or same-source rows (not independent "
            "evidence); see the integrity duplicates finding for repeated or conflicting records"
        )
    if shared is not None and shared.get("constant_entities"):
        caveats.append(f"{shared['constant_entities']} entities have no label variation among their usable rows")
    if rtop is not None and _flag(rtop.verified) is None:
        caveats.append("relationship not verifiable on discovery rows (too few entities)")
    if rtop is not None and dependent:
        caveats.append(
            "within-entity significance treats an entity's rows as independent; with time order or source groups "
            "declared it is approximate"
        )
    if rtop is not None:
        caveats.append("a shared direction is not evidence of identical functions across entities")
    if entity_caveat:
        caveats.append(entity_caveat)
    if reversals:
        caveats.append(f"{reversals} pooled-versus-within direction reversal(s)")
    if proxies:
        caveats.append("entity-proxy features present: a global model can memorize entity level through them")
    evidence = _evidence_text(shared, rstate, rtop, gstate)
    rows.append(
        {
            "regime": "known entities (interpolation within reference)",
            "evidence_category": cat,
            "meaning": CATEGORIES[cat],
            "why": why,
            "evidence": evidence,
            "evidence_strength": (
                "insufficient"
                if cat == "insufficient"
                else "exploratory: the relationship evidence was not verifiable on discovery rows"
                if rtop is not None and _flag(rtop.verified) is None
                else "verified on discovery rows"
                if rtop is not None and _flag(rtop.verified) is True
                else "geometry channels only"
            ),
            "next_experiment": nxt,
            "caveats": "; ".join(caveats) or "none recorded",
        }
    )
    rows.append(_cold_row(shared, cold, rstate, rtop, cat, cfg))
    t = pd.DataFrame(rows)
    r.table("entity_scope_synthesis", t)
    r.add(
        "entity_scope",
        "synthesis",
        "descriptive",
        "review" if t.evidence_category.isin(["inconclusive", "insufficient"]).any() else "info",
        "; ".join(f"{x.regime}: {x.evidence_category}" for x in t.itertuples()) + ".",
        {
            "regimes": t.regime.tolist(),
            "categories": t.evidence_category.tolist(),
            "local_margin": m,
            "relationship_channel": rstate,
            "neighbour_channel": gstate,
            "cold_start": cold,
        },
        "entity_scope_synthesis",
        None,
        "These are statistical hypotheses about model scope, not a guarantee that any trained model is optimal. "
        "Equivalence needs the interval of the within-minus-cross difference wholly inside the margin; overlap is not "
        "equivalence. Different regimes can warrant different answers. Local models need enough rows per entity; a "
        "global model is unverified until tested on the deployment regime.",
    )


def _evidence_text(shared, rstate, rtop, gstate):
    if shared is None:
        return "no matched neighbour comparison"
    S = shared["summary"]

    def f(name):
        v = S[name]
        return f"{v[0]:.2f} [{v[1]:.2f}, {v[2]:.2f}]" if np.isfinite(v[1]) else f"{v[0]:.2f} (no interval)"

    txt = (
        f"within association {f('within_association')}; cross transfer {f('cross_transfer')}; difference "
        f"{f('within_minus_cross')}; entity level {f('entity_level')}; neighbour channel {gstate}; relationship "
        f"channel {rstate.replace('_', ' ')}"
    )
    if rtop is not None:
        txt += f" ({rtop.feature}, {rtop.contrast})"
    return txt


def _cold_row(shared, cold, rstate, rtop, known_cat, cfg):
    m = cfg.local_margin
    base = {"regime": "new entities (cold start)"}
    if cold is None:
        return {
            **base,
            "evidence_category": "insufficient",
            "meaning": CATEGORIES["insufficient"],
            "why": "no discovery rows from unseen entities (the partitions do not imitate cold start)",
            "evidence": "not assessed",
            "next_experiment": "re-audit with deployment='new_entity' to assess cold start",
            "caveats": "not assessed",
        }
    g, (lo, hi) = cold["cold_transfer_mean"], cold["cold_transfer_ci"]
    A = shared["summary"]["within_association"]
    P = shared["summary"]["entity_level"]
    verified_unseen = rtop is not None and _flag(rtop.verified) is True and rstate.startswith("consistent")
    evidence = (
        f"unseen-entity transfer {g:.2f}"
        + (f" [{lo:.2f}, {hi:.2f}]" if np.isfinite(lo) else " (no interval)")
        + f" over {cold['entities']} unseen entities (pool {cold['pool']} rows, as in the known panel); known raw "
        f"cross-entity transfer {shared['summary']['cross_transfer_raw'][0]:.2f}; known within association "
        f"{A[0]:.2f}; entity level {P[0]:.2f}"
    )
    caveat = cold["interval"]
    if cold["entities"] < cfg.min_entities:
        return {
            **base,
            "evidence_category": "insufficient",
            "meaning": CATEGORIES["insufficient"],
            "why": f"only {cold['entities']} unseen entities (fewer than {cfg.min_entities}); descriptive estimate only",
            "evidence": evidence,
            "next_experiment": "collect more unseen entities before judging transfer to new entities",
            "caveats": caveat,
        }
    # A new entity's own level is unknown at prediction time, so its transfer is compared on raw targets with the
    # known panel's raw cross-entity transfer (same k, same pool size, entity-balanced).
    Braw = shared["summary"]["cross_transfer_raw"]
    level_unknown = np.isfinite(P[1]) and P[1] > m
    reaches = np.isfinite(lo) and lo >= Braw[0] - m  # positive transfer claims need the interval to reach it
    worse = np.isfinite(hi) and hi < Braw[0] - m  # clearly below what known entities give each other
    if not np.isfinite(lo) or worse:
        cat = "inconclusive"
        why = (
            "the unseen-entity interval is unavailable"
            if not np.isfinite(lo)
            else f"unseen entities gain less from known entities ({g:.2f}) than known entities gain from each other "
            f"({Braw[0]:.2f}): support or population shift"
        )
    elif known_cat in ("localized", "entity_level_only"):
        cat = known_cat
        why = f"unseen entities transfer no better than known entities do across entities ({g:.2f} vs {Braw[0]:.2f})"
    elif known_cat in ("shared", "shared_heterogeneous") and reaches:
        cat = "shared_heterogeneous" if (known_cat == "shared_heterogeneous" or level_unknown) else "shared"
        why = f"unseen entities borrow from known entities as known entities do from each other ({g:.2f} vs " + (
            f"{Braw[0]:.2f})" + ("; entity levels differ and are unknown for a new entity" if level_unknown else "")
        )
    elif known_cat in ("shared", "shared_heterogeneous"):
        cat = "inconclusive"
        why = f"transfer to unseen entities is not confirmed: interval [{lo:.2f}, {hi:.2f}] vs known {Braw[0]:.2f}"
    elif verified_unseen:
        cat, why = "shared_heterogeneous", f"the within-entity relationship ({rtop.feature}) holds on unseen entities"
    else:
        cat, why = "inconclusive", "the known-entity evidence is inconclusive"
    nxt = {
        "shared": "validate on whole held-out entities",
        "shared_heterogeneous": "a global model needs entity context available at prediction time (or early data)",
        "localized": "expect weak transfer to new entities; consider collecting initial data per new entity",
        "entity_level_only": "estimate a new entity's level from early data or context; features alone do not transfer",
        "inconclusive": "collect more unseen entities or refine the representation",
    }[cat]
    return {
        **base,
        "evidence_category": cat,
        "meaning": CATEGORIES[cat],
        "why": why,
        "evidence": evidence,
        "next_experiment": nxt,
        "caveats": caveat,
    }
