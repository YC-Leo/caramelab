"""Matched-scope sensitivity of descriptive feature geometry; no learner."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from .statistics import loss
from .representation import sample
from .schema import missing, finite, cat


def route_review(lo, hi, overlap, cfg):
    """Name why the grid needs review; returns (review_flag, review_reasons, notes).

    With a target, review is for conclusions that change with the settings: contrast at least `contrast_present`
    under some settings but not others, or a sign reversal beyond that band. A spread in magnitude with a consistent
    direction, the absence of contrast under every setting, and metric-dependent neighbourhoods are notes. Without
    a target contrast, metric-dependent neighbourhoods are the review reason, because geometry is then the finding.
    """
    review, notes = [], []
    low_overlap = overlap is not None and overlap < cfg.overlap_review
    if lo is None:
        if low_overlap:
            review.append("metric_dependent_neighbourhoods")
        return bool(review), review, notes
    band = cfg.contrast_present
    if lo < band <= hi:
        review.append("contrast_setting_dependent")
    if lo <= -band and hi >= band:
        review.append("direction_change")
    if hi < band:
        notes.append("no_setting_shows_contrast")
    if lo >= band and hi - lo >= cfg.contrast_spread_review:
        notes.append("magnitude_spread")
    if low_overlap:
        notes.append("metric_dependent_neighbourhoods")
    return bool(review), review, notes


def audit_sensitivity(r, X, groups, df, target, task, cfg, budget):
    if cfg is None:
        return
    rng = np.random.default_rng(budget.seed + 1717)
    ref, d, e = [np.asarray(a, dtype=int) for a in groups]
    y = None
    if target is not None:
        good = ~missing(df[target])
        ref, d, e = [a[good[a]] for a in (ref, d, e)]
        y = finite(df[target]) if task == "regression" else cat(df[target]).to_numpy()
    if "cosine" in cfg.metrics:
        # Same cohort for all metric variants; zero vectors undefined under cosine.
        def usable(a):
            n = np.linalg.norm(X[a], axis=1)
            return a[np.isfinite(n) & (n > 1e-12)]

        ref, d, e = map(usable, (ref, d, e))
    n = min(cfg.reference_per_panel, len(ref) // cfg.panels)
    qn = min(cfg.query_rows, len(d), len(e))
    maxk = max(cfg.neighbors)
    if min(n, qn) < 30 or maxk >= n / 2 or 48 * n * qn * cfg.panels * len(cfg.metrics) > budget.max_bytes // 2:
        r.add(
            "sensitivity",
            "matched_grid",
            "unsupported",
            "info",
            "Insufficient common reference/query support or sensitivity work budget.",
        )
        return
    panels = np.split(rng.choice(ref, n * cfg.panels, replace=False), cfg.panels)
    queries = {"discovery": sample(d, qn, rng), "evaluation": sample(e, qn, rng)}
    r.table(
        "sensitivity_positions",
        pd.DataFrame(
            [(f"reference_{i + 1}", int(j)) for i, a in enumerate(panels) for j in a]
            + [(p, int(j)) for p, a in queries.items() for j in a],
            columns=["partition", "row_position"],
        ),
    )
    # Require nondegenerate regression scale for pair loss; geometry results still valid.
    scale = float(np.std(y[np.concatenate(panels)])) if task == "regression" else 1.0
    target_ok = y is not None and np.isfinite(scale) and scale > 1e-10
    if task == "classification":
        target_ok = target_ok and len(np.unique(y[np.concatenate(panels)])) > 1
    grid = {}
    eligible = {}
    for part, q in queries.items():
        keep = np.ones(qn, bool)
        for i, a in enumerate(panels):
            for metric in cfg.metrics:
                dist = cdist(X[q], X[a], metric=metric)
                sort = np.argsort(dist, axis=1, kind="stable")
                values = np.take_along_axis(dist, sort[:, : maxk + 1], axis=1)
                keep &= np.isfinite(values).all(1)
                for k in cfg.neighbors:
                    keep &= ~np.isclose(values[:, k - 1], values[:, k], rtol=1e-9, atol=1e-12)
                grid[part, i, metric] = (sort[:, :maxk], values)
        eligible[part] = keep
    # All comparisons across panels, metrics and scales use fixed query rows.
    counts = {p: int(v.sum()) for p, v in eligible.items()}
    r.table(
        "sensitivity_query_scope",
        pd.DataFrame(
            [(p, int(row), bool(ok)) for p, q in queries.items() for row, ok in zip(q, eligible[p])],
            columns=["partition", "row_position", "eligible_all_settings"],
        ),
    )
    rows = []
    for part, q in queries.items():
        keep = eligible[part]
        for i, a in enumerate(panels):
            # Global pair loss for the exact same query/reference cohort.
            gl = None
            if target_ok and keep.sum() >= 30:
                gl = float(loss(y, q[keep], a[None, :], task, scale).mean())
                if not np.isfinite(gl):
                    gl = None
            for metric in cfg.metrics:
                ordering, dist = grid[part, i, metric]
                base = grid[part, i, "euclidean"][0]
                for k in cfg.neighbors:
                    r0 = dist[:, k - 1]
                    discovery = grid["discovery", i, metric][1][:, k - 1]
                    cut = (
                        float(np.quantile(discovery[eligible["discovery"]], 0.95))
                        if counts["discovery"] >= 30
                        else None
                    )
                    over = None
                    local = None
                    ratio = None
                    outside = None
                    if counts[part] >= 30:
                        over = float(np.any(ordering[keep, :k, None] == base[keep, None, :k], axis=2).sum(1).mean() / k)
                        if cut is not None:
                            outside = float((r0[keep] > cut).mean())
                        if gl is not None:
                            local = float(loss(y, q[keep], a[ordering[keep, :k]], task, scale).mean())
                            if not np.isfinite(local):
                                local = None
                            if local is not None and gl > 1e-12:
                                ratio = 1 - local / gl
                    rows.append(
                        dict(
                            partition=part,
                            panel=i + 1,
                            metric=metric,
                            neighbors=k,
                            reference_n=n,
                            query_n=qn,
                            eligible_n=counts[part],
                            overlap_euclidean=over,
                            global_pair_loss=gl,
                            local_pair_loss=local,
                            contrast_gain=ratio,
                            outside_discovery_support=outside,
                        )
                    )
    t = pd.DataFrame(rows)
    r.table("sensitivity_grid", t)
    ev = t[t.partition == "evaluation"]

    def span(v):
        z = v.dropna()
        return (float(z.min()), float(z.max())) if len(z) else (None, None)

    lo, hi = span(ev.contrast_gain)
    ol, oh = span(ev[ev.metric != "euclidean"].overlap_euclidean)
    delta = hi - lo if lo is not None else None
    conflict = bool(lo is not None and lo < 0 < hi)
    flag, reasons, notes = route_review(lo, hi, ol, cfg)
    stats = {
        "evaluation_eligible": counts["evaluation"],
        "discovery_eligible": counts["discovery"],
        "queries_per_partition": qn,
        "reference_per_panel": n,
        "panels": cfg.panels,
        "settings_per_partition": cfg.panels * len(cfg.metrics) * len(cfg.neighbors),
        "min_eval_gain": lo,
        "max_eval_gain": hi,
        "eval_gain_span": delta,
        "direction_change": conflict,
        "min_eval_overlap": ol,
        "review_flag": flag,
        "review_reasons": reasons,
        "review_notes": notes,
        "target_contrast_available": lo is not None,
    }
    supported = min(counts.values()) >= 30
    r.add(
        "sensitivity",
        "matched_grid",
        "descriptive" if supported else "inconclusive",
        ("warning" if flag else "info") if supported else "review",
        "Fixed-grid sensitivity across disjoint reference panels, distance metrics and neighborhood sizes."
        if supported
        else "Too few queries are untied and finite across every setting.",
        stats,
        "sensitivity_grid",
        "sensitivity_grid_plot",
        "Same complete supported queries across all settings; excludes boundary ties, zero-norm vectors under "
        "cosine, and missing labels when target supplied. Disjoint reference panels share encoding and queries, so "
        "their estimates are not independent replicates. Contrast gain = 1 - local/global pair loss, not prediction "
        "R², a noise floor, or a probability. Overlap compares metrics within a panel, not across different "
        "reference rows. Thresholds are descriptive review cues, not confidence levels; never select a metric by "
        "evaluation performance. With a target, review is raised only when contrast appears under some settings and "
        "not others, or reverses sign; review_reasons and review_notes name what was seen.",
    )
