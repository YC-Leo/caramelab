"""Reference-binned information diagnostics. Descriptive, not hypothesis tests.

All entropy terms on a pair use exactly the same jointly observed rows.
No prediction, optimization, permutation significance or conditional independence
claim. Miller-Madow is a first-order bias correction, not a guarantee.
"""

import numpy as np
import pandas as pd
from .schema import numeric, finite, cat

MIN_N = 100


def discretize(series, ref, positions, bins=4, categorical=False, max_levels=8):
    """Return reference-defined codes and display labels. Missing/unseen = -1."""
    if numeric(series) and not categorical:
        x = finite(series)
        known = x[ref]
        known = known[np.isfinite(known)]
        if len(known) < 2:
            return None, []
        levels = np.unique(known)
        if len(levels) < 2:
            return None, []
        if len(levels) <= bins:
            z = pd.Index(levels).get_indexer(x[positions])
            return z, [f"{v:.8g}" for v in levels]
        edges = np.unique(np.quantile(known, np.arange(1, bins) / bins))
        edges = edges[(edges > levels[0]) & (edges < levels[-1])]
        if not len(edges):
            return None, []
        vals = x[positions]
        z = np.searchsorted(edges, vals, side="right")
        z[~np.isfinite(vals)] = -1
        bounds = np.r_[-np.inf, edges, np.inf]
        labels = [f"[{a:.6g}, {b:.6g})" for a, b in zip(bounds[:-1], bounds[1:])]
        return z, labels
    values = cat(series)
    levels = sorted(values.iloc[ref].dropna().unique().tolist())
    if not 2 <= len(levels) <= max_levels:
        return None, []
    # Index lookup: unseen and missing values map to -1 (a Categorical with unseen values is deprecated in pandas).
    return pd.Index(levels, dtype=object).get_indexer(values.iloc[positions].astype(object)).astype(int), levels


def entropy(count):
    c = np.asarray(count).ravel()
    c = c[c > 0]
    n = c.sum()
    if n == 0:
        return np.nan, np.nan
    p = c / n
    h = -float(np.sum(p * np.log2(p)))
    return h, h + (len(c) - 1) / (2 * n * np.log(2))


def pair_information(x, z, y, nx, nz, ny):
    good = (x >= 0) & (z >= 0) & (y >= 0)
    n = int(good.sum())
    if n < MIN_N:
        return None
    tab = np.bincount((x[good] * nz + z[good]) * ny + y[good], minlength=nx * nz * ny).reshape(nx, nz, ny)
    # require adequate support across observed joint feature cells; rare outcomes
    # and sparse target tables still limit the correction.
    joint = tab.sum(2)
    sparse = float(joint[joint < 10].sum() / n)
    if sparse > 0.1:
        return None
    hy, hyc = entropy(tab.sum((0, 1)))
    if hy <= 1e-12:
        return None

    def mi(feat):
        h, hc = entropy(feat.sum(1))
        hj, hjc = entropy(feat)
        return h + hy - hj, hc + hyc - hjc

    ix, ixc = mi(tab.sum(1))
    iz, izc = mi(tab.sum(0))
    ij, ijc = mi(tab.reshape(nx * nz, ny))
    return {
        "n": n,
        "coverage": n / len(y),
        "target_entropy_bits": hy,
        "x_mi": ix / hy,
        "z_mi": iz / hy,
        "joint_mi": ij / hy,
        "x_adjusted": ixc / hy,
        "z_adjusted": izc / hy,
        "joint_adjusted": ijc / hy,
        "interaction_raw": (ij - ix - iz) / hy,
        "interaction_adjusted": (ijc - ixc - izc) / hy,
        "additional_z_given_x": (ijc - ixc) / hy,
        "additional_x_given_z": (ijc - izc) / hy,
        "sparse_feature_cell_fraction": sparse,
        "occupied_joint_target_cells": int((tab > 0).sum()),
        "possible_joint_target_cells": int(tab.size),
    }


def marginal_information(x, y, nx, ny):
    good = (x >= 0) & (y >= 0)
    n = int(good.sum())
    if n < MIN_N:
        return None
    t = np.bincount(x[good] * ny + y[good], minlength=nx * ny).reshape(nx, ny)
    hy, hyc = entropy(t.sum(0))
    hx, hxc = entropy(t.sum(1))
    hxy, hxyc = entropy(t)
    if hy <= 1e-12 or t.sum(1)[t.sum(1) < 10].sum() / n > 0.1:
        return None
    return (hx + hy - hxy) / hy, (hxc + hyc - hxyc) / hy, n


def choose_pairs(n, cap, seed):
    """Uniform deterministic sample without forming a quadratic Python list."""
    tot = n * (n - 1) // 2
    if not tot:
        return []
    ids = np.arange(tot) if tot <= cap else np.sort(np.random.default_rng(seed).choice(tot, cap, replace=False))
    starts = np.cumsum(np.r_[0, np.arange(n - 1, 0, -1)])
    i = np.searchsorted(starts, ids, side="right") - 1
    return zip(i, i + 1 + ids - starts[i])


def _sample(ix, cap, rng):
    return np.sort(rng.choice(ix, cap, replace=False)) if len(ix) > cap else np.sort(ix)


def audit_information(r, df, cols, target, task, a, b, c, budget):
    if target is None:
        r.add("information", "nonlinear_joint", "not_applicable", "info", "Target not supplied.")
        return
    rng = np.random.default_rng(budget.seed + 401)
    d, e = _sample(b, budget.discovery, rng), _sample(c, budget.evaluation, rng)
    # use sampled rows only; bin boundaries built on complete reference values
    if (len(d) + len(e)) * len(cols) * 8 > budget.max_bytes // 2:
        r.add("information", "nonlinear_joint", "unsupported", "info", "Binned sample exceeds work-array budget.")
        return
    ix = np.r_[d, e]
    nd = len(d)
    y, yl = discretize(df[target], a, ix, bins=6, categorical=task == "classification", max_levels=budget.max_classes)
    if y is None:
        r.add(
            "information",
            "nonlinear_joint",
            "inconclusive",
            "info",
            "Reference target has insufficient bin/class variation.",
        )
        return
    values = {}
    labels = {}
    m = []
    for col in cols:
        x, l = discretize(df[col], a, ix)
        if x is None:
            continue
        values[col] = x
        labels[col] = l
        md = marginal_information(x[:nd], y[:nd], len(l), len(yl))
        me = marginal_information(x[nd:], y[nd:], len(l), len(yl))
        m.append(
            {
                "feature": col,
                "bins": len(l),
                "discovery_adjusted": md[1] if md else None,
                "evaluation_adjusted": me[1] if me else None,
                "discovery_n": md[2] if md else 0,
                "evaluation_n": me[2] if me else 0,
            }
        )
    if m:
        table = pd.DataFrame(m)
        r.table("nonlinear_marginal", table)
        r.add(
            "information",
            "nonlinear_marginal",
            "descriptive" if table.discovery_adjusted.notna().any() else "inconclusive",
            "review",
            "Binned target information by feature; reference bins, discovery ranking, held-out effects.",
            {"eligible_features": len(m), "sample_discovery": len(d), "sample_evaluation": len(e)},
            "nonlinear_marginal",
            "information_marginal",
            "Adjusted mutual information divided by target entropy (not sklearn adjusted MI); may be negative after "
            "bias correction. Binning may hide fine-scale dependence.",
        )
    names = list(values)
    total = len(names) * (len(names) - 1) // 2
    # cap Python table memory as well as pair computation; no complete scan claim
    cap = min(budget.max_interaction_pairs, max(1, budget.max_bytes // 4096))
    selected = []
    attempted = 0
    for i, j in choose_pairs(len(names), cap, budget.seed + 402):
        attempted += 1
        x, z = names[i], names[j]
        info = pair_information(values[x][:nd], values[z][:nd], y[:nd], len(labels[x]), len(labels[z]), len(yl))
        if info is not None:
            selected.append({"feature_a": x, "feature_b": z, **info})
    meta = {
        "eligible_features": len(names),
        "possible_pairs": total,
        "screened_pairs": attempted,
        "supported_discovery_pairs": len(selected),
        "target_bins_or_classes": len(yl),
        "discovery_sample": len(d),
        "evaluation_sample": len(e),
    }
    if not selected:
        r.add(
            "information",
            "nonlinear_joint",
            "inconclusive",
            "info",
            "No binned feature pair has adequate discovery support.",
            meta,
        )
        return
    screen = (
        pd.DataFrame(selected)
        .sort_values("interaction_adjusted", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    r.table("interaction_discovery", screen)
    final = []
    for rank, row in screen.head(budget.interaction_top).iterrows():
        x, z = row.feature_a, row.feature_b
        val = pair_information(values[x][nd:], values[z][nd:], y[nd:], len(labels[x]), len(labels[z]), len(yl))
        final.append(
            {
                "rank": int(rank + 1),
                "feature_a": x,
                "feature_b": z,
                **{"discovery_" + k: v for k, v in row.items() if k not in ("feature_a", "feature_b")},
                **{
                    "evaluation_" + k: (val[k] if val else None)
                    for k in selected[0]
                    if k not in ("feature_a", "feature_b")
                },
            }
        )
    table = pd.DataFrame(final)
    r.table("interaction_selected", table)
    top = table.iloc[0]
    ev = top.evaluation_interaction_adjusted
    r.add(
        "information",
        "nonlinear_joint",
        "descriptive" if pd.notna(ev) else "inconclusive",
        "review",
        f"Screened {attempted:,}/{total:,} feature pairs. Discovery top: {top.feature_a} "
        f"+ {top.feature_b}; held-out excess information {ev:.3f}."
        if pd.notna(ev)
        else f"Screened {attempted:,}/{total:,} pairs; discovery top lacks evaluation support.",
        {
            **meta,
            "heldout_pairs": int(table.evaluation_interaction_adjusted.notna().sum()),
            "selected_discovery_excess": float(top.discovery_interaction_adjusted),
            "selected_evaluation_excess": float(ev) if pd.notna(ev) else None,
        },
        "interaction_selected",
        "interaction_bar",
        "Excess = joint MI minus both marginal MI values, normalized by target entropy. Positive suggests "
        "pair-level synergy at this binning; negative can reflect redundancy. It is not conditional relevance given "
        "the entire feature set, nor proof of a missing feature. Selection is discovery-only. No p-values.",
    )
    if pd.notna(ev):
        a0, b0 = top.feature_a, top.feature_b
        x, z = values[a0][nd:], values[b0][nd:]
        yy = y[nd:]
        g = (x >= 0) & (z >= 0) & (yy >= 0)
        nx, nz, ny = len(labels[a0]), len(labels[b0]), len(yl)
        counts = np.bincount((x[g] * nz + z[g]) * ny + yy[g], minlength=nx * nz * ny).reshape(nx * nz, ny)
        nn = counts.sum(1)
        good = nn >= 10
        if ny <= 20:
            t = pd.DataFrame(counts[good] / nn[good, None], columns=["target:" + str(v) for v in yl])
            t.insert(0, "n", nn[good])
            t.insert(0, "cell", [f"{labels[a0][i // nz]} × {labels[b0][i % nz]}" for i in np.flatnonzero(good)])
            r.table("interaction_cells", t)
            r.add(
                "information",
                "interaction_cells",
                "descriptive",
                "info",
                "Held-out target distribution for discovery-selected feature pair.",
                {"rows_per_cell_minimum": 10},
                "interaction_cells",
                "interaction_heatmap",
                "Rows with fewer than 10 held-out observations omitted from display; full pair metrics use common support.",
            )
