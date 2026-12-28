"""Two-panel target ambiguity audit. No predictive fitting or cause attribution."""

import itertools
import numpy as np
import pandas as pd
from .geometry import encode, nearest_independent
from .schema import missing, datetime_values
from .information import discretize
from .inference import null_donors, permutation_p


def sample(ix, cap, rng):
    ix = np.asarray(ix, int)
    return np.sort(rng.choice(ix, cap, replace=False)) if len(ix) > cap else np.sort(ix)


def reference_panels(df, ref, mode, time_col, entity, budget, rng):
    """Disjoint target-blind panels; group or chronological partition if declared."""
    if entity and mode in ("group", "group_forward"):
        keys = df[entity].iloc[ref]
        u = rng.permutation(keys.unique())
        a = ref[keys.isin(u[: len(u) // 2]).to_numpy()]
        b = ref[keys.isin(u[len(u) // 2 :]).to_numpy()]
        method = "disjoint reference entities"
    elif time_col:
        t = datetime_values(df[time_col], time_col).iloc[ref]
        u = np.sort(t.unique())
        a = ref[t.isin(u[: len(u) // 2]).to_numpy()]
        b = ref[t.isin(u[len(u) // 2 :]).to_numpy()]
        method = "early/late reference timestamps"
    else:
        seq = rng.permutation(ref)
        a, b = np.array_split(seq, 2)
        method = "disjoint randomized reference rows"
    cap = max(1, budget.saturation_reference // 2)
    return sample(a, cap, rng), sample(b, cap, rng), method


def panel_metrics(y, q, ja, jb, task, scale):
    """Cross-panel U-type contrast (all Cartesian cross pairs), not predictions."""
    ya, yb = y[ja], y[jb]
    yy = y[q]
    if task == "classification":
        # k is small; iterate over A positions to bound work arrays.
        cross = sum(np.sum(ya[:, i, None] != yb, axis=1) for i in range(ya.shape[1])) / (ya.shape[1] * yb.shape[1])
        qa = (ya != yy[:, None]).mean(1)
        qb = (yb != yy[:, None]).mean(1)
        alt = []
        strength = []
        within = []
        for x, z in zip(ya, yb):
            ua, ca = np.unique(x, return_counts=True)
            ub, cb = np.unique(z, return_counts=True)
            ia = ca.argmax()
            ib = cb.argmax()
            within.append(1 - 0.5 * (np.sum((ca / len(x)) ** 2) + np.sum((cb / len(z)) ** 2)))
            if ua[ia] == ub[ib] and ca[ia] > len(x) / 2 and cb[ib] > len(z) / 2:
                alt.append(ua[ia])
                strength.append(min(ca[ia] / len(x), cb[ib] / len(z)))
            else:
                alt.append(None)
                strength.append(0.0)
        strength = np.asarray(strength)
        alt = np.asarray(alt, object)
        contradiction = np.where((alt != yy) & (strength > 0), strength, 0.0)
        within = np.asarray(within)
        extra = {
            "common_majority": alt,
            "common_majority_support": strength,
            "contradiction_score": contradiction,
            "within_panel_ambiguity": within,
            "between_panel_ambiguity": np.maximum(0, cross - within),
        }
    else:
        # Use centered pair identity to avoid subtracting large raw squares.
        a = (ya - yy[:, None]) / scale
        b = (yb - yy[:, None]) / scale
        qa = 0.5 * (a * a).mean(1)
        qb = 0.5 * (b * b).mean(1)
        ma = a.mean(1)
        mb = b.mean(1)
        cross = 0.5 * (a.var(1) + b.var(1) + (ma - mb) ** 2)
        extra = {
            "panel_mean_gap": np.abs(ma - mb),
            "panel_within_dispersion": 0.5 * (a.var(1) + b.var(1)),
            "within_panel_ambiguity": 0.5 * (a.var(1) + b.var(1)),
            "between_panel_ambiguity": 0.5 * (ma - mb) ** 2,
        }
    return dict(
        reference_ambiguity=cross,
        query_disagreement=(qa + qb) / 2,
        query_panel_a=qa,
        query_panel_b=qb,
        query_excess=(qa + qb) / 2 - cross,
        **extra,
    )


def neighbor_panels(X, a, b, q, maxk, budget, source=None):
    """Nearest rows of panels a and b for each query; duplicates and same-source rows excluded (infinite distance)."""
    batch = max(1, min(budget.batch, budget.max_bytes // max(24 * max(len(a), len(b)), 1)))
    ja, da, _ = nearest_independent(X, a, q, maxk + 1, batch, source)
    jb, db, _ = nearest_independent(X, b, q, maxk + 1, batch, source)
    return ja, da, jb, db


def panel_frame(y, q, neighbors, k, task, scale, cuts=None):
    ja, da, jb, db = neighbors
    ma = da[:, :k].mean(1)
    mb = db[:, :k].mean(1)
    ties = np.isclose(da[:, k - 1], da[:, k], rtol=1e-9, atol=1e-12) | np.isclose(
        db[:, k - 1], db[:, k], rtol=1e-9, atol=1e-12
    )
    # Match radius is the average normalized distance, not a density estimate.
    if cuts is None:  # unmatched queries (infinite distance) do not set the support radius
        fa, fb = ma[np.isfinite(ma)], mb[np.isfinite(mb)]
        cuts = (
            float(np.quantile(fa, 0.95)) if len(fa) else np.inf,
            float(np.quantile(fb, 0.95)) if len(fb) else np.inf,
        )
    vals = panel_metrics(y, q, ja[:, :k], jb[:, :k], task, scale)
    numeric = [v for v in vals.values() if np.asarray(v).dtype.kind in "fiu"]
    good = (ma <= cuts[0]) & (mb <= cuts[1]) & ~ties & np.logical_and.reduce([np.isfinite(v) for v in numeric])
    f = pd.DataFrame(
        dict(
            row_position=q,
            distance_a=ma,
            distance_b=mb,
            distance=np.maximum(ma, mb),
            boundary_tie=ties,
            outside_support=(ma > cuts[0]) | (mb > cuts[1]),
            eligible=good,
            **vals,
        )
    )
    if task == "classification":
        f["contradiction_score"] = f.contradiction_score.where(good, np.nan)
    return f, cuts


def same_scope_summary(f, keep):
    z = f.loc[keep]
    return {
        "n": len(z),
        "reference_ambiguity": float(z.reference_ambiguity.mean()) if len(z) else None,
        "query_disagreement": float(z.query_disagreement.mean()) if len(z) else None,
        "query_excess": float(z.query_excess.mean()) if len(z) else None,
        "within_panel_ambiguity": float(z.within_panel_ambiguity.mean()) if len(z) else None,
        "between_panel_ambiguity": float(z.between_panel_ambiguity.mean()) if len(z) else None,
    }


def contrast_plan(codes, band, z, keep, min_n):
    """High/low bins selected on discovery only, on overlapping distance strata."""
    valid = keep & (codes >= 0) & np.isfinite(z)
    levels = np.unique(codes[valid])
    bands = np.unique(band[valid])
    best = None
    for lo, hi in itertools.combinations(levels, 2):
        cells = []
        for s in bands:
            x = z[valid & (codes == lo) & (band == s)]
            y = z[valid & (codes == hi) & (band == s)]
            if min(len(x), len(y)) >= min_n:
                cells.append((int(s), len(x), len(y), float(y.mean() - x.mean())))
        if len(cells) < 2:
            continue
        weights = np.array([min(x[1], x[2]) for x in cells], float)
        weights /= weights.sum()
        effect = float(np.dot(weights, [x[3] for x in cells]))
        if effect < 0:
            lo0, hi0 = hi, lo
        else:
            lo0, hi0 = lo, hi
        plan = {
            "lo": int(lo0),
            "hi": int(hi0),
            "bands": [x[0] for x in cells],
            "weights": weights,
            "discovery_gap": abs(effect),
        }
        if best is None or plan["discovery_gap"] > best["discovery_gap"]:
            best = plan
    return best


def evaluate_plan(codes, band, z, keep, plan, min_n, reps=0, rng=None):
    """Fixed discovery bands, weights and direction; no evaluation re-selection."""
    cells = []
    effects = []
    for s in plan["bands"]:
        a = z[keep & (codes == plan["lo"]) & (band == s)]
        b = z[keep & (codes == plan["hi"]) & (band == s)]
        if min(len(a), len(b)) < min_n or not (np.isfinite(a).all() and np.isfinite(b).all()):
            return None, None, None, None
        cells.append((a, b))
        effects.append(float(b.mean() - a.mean()))
    weights = plan["weights"]
    effect = float(np.dot(weights, effects))
    ci = None
    if reps:
        draws = np.zeros(reps)
        for w, (a, b) in zip(weights, cells):
            # independent conditional query-row resampling in fixed cells; fixed panels.
            for j in range(0, reps, 64):
                n = min(64, reps - j)
                draws[j : j + n] += w * (
                    rng.choice(b, (n, len(b)), replace=True).mean(1) - rng.choice(a, (n, len(a)), replace=True).mean(1)
                )
        ci = np.quantile(draws, [0.025, 0.975]).tolist()
    return effect, ci, int(sum(len(a) for a, b in cells)), int(sum(len(b) for a, b in cells))


NULL_REPS = 199
LARGE = 0.8  # conventional 'large' standardized mean difference (Cohen); smaller replicated gaps are reported as modest


def permutation_null(codes, band, z, keep, plan, reps, rng):
    """Evaluation gaps with context labels permuted inside each fixed distance band (exchangeable rows only).

    Discovery fixed the context, its bins, bands, weights and direction, so this is a conditional randomization test
    of the evaluation gap: it asks whether the held-out gap exceeds what arbitrary relabelling of the same evaluation
    rows produces. Returns the null draws.
    """
    draws = np.zeros(reps)
    for w, s in zip(plan["weights"], plan["bands"]):
        m = keep & np.isin(codes, [plan["lo"], plan["hi"]]) & (band == s)
        v, hi = z[m], codes[m] == plan["hi"]
        nh = int(hi.sum())
        for j in range(reps):
            p = rng.permutation(len(v))
            draws[j] += w * (v[p[:nh]].mean() - v[p[nh:]].mean())
    return draws


def design_null(codes, band, z, keep, plan, rows, design, reps, rng):
    """Evaluation gaps with context labels moved under the inference design (whole groups, within-group or serial
    shifts), only among the evaluation rows the gap uses. Returns (draws or None, design info)."""
    if design is None:
        return None, {"null_basis": "withheld: rows are not exchangeable and no inference design was given"}
    m = keep & np.isin(codes, [plan["lo"], plan["hi"]])
    idx = np.flatnonzero(m)
    donors, info = null_donors(design, rows[idx], np.zeros(len(idx), int), codes[idx], reps, rng)
    if donors is None:
        return None, info
    draws = np.zeros(len(donors))
    for j, dn in enumerate(donors):
        c = codes.copy()
        c[idx] = codes[idx][dn]
        total = 0.0
        for w, s in zip(plan["weights"], plan["bands"]):
            inb = m & (band == s)
            hi, lo = inb & (c == plan["hi"]), inb & (c == plan["lo"])
            total += w * (z[hi].mean() - z[lo].mean()) if hi.any() and lo.any() else np.nan
        draws[j] = total
    return draws, info


def context_scan(r, df, cols, ref, d, e, task, cfg, budget, time_col, mode, entity, design=None):
    """Find one discovery-ranked context per channel; fixed distance overlap."""
    dk = d.eligible.to_numpy()
    ek = e.eligible.to_numpy()
    if dk.sum() < 50:
        return
    edges = np.unique(np.quantile(d.distance.to_numpy()[dk], [1 / 3, 2 / 3]))
    db = np.digitize(d.distance, edges)
    eb = np.digitize(e.distance, edges)
    ix = np.r_[d.row_position, e.row_position]
    nd = len(d)
    features = [(c, df[c]) for c in cols]
    if time_col:
        name = "time_context: 6-hour block"
        while name in cols:
            name = "_" + name
        features.append((name, (datetime_values(df[time_col], time_col).dt.hour // 6).astype(int)))
    channels = ["reference_ambiguity", "query_excess"]
    selected = {}
    ranks = []
    for col, s in features:
        codes, labels = discretize(s, ref, ix)
        if codes is None:
            continue
        for channel in channels:
            plan = contrast_plan(codes[:nd], db, d[channel].to_numpy(), dk, cfg.min_stratum)
            if plan is None:
                continue
            ranks.append({"channel": channel, "context": col, "discovery_gap": plan["discovery_gap"]})
            if channel not in selected or plan["discovery_gap"] > selected[channel][0]["discovery_gap"]:
                selected[channel] = plan, col, codes, labels
    if not selected:
        return
    r.table(
        "ambiguity_context_screen",
        pd.DataFrame(ranks).sort_values(["channel", "discovery_gap"], ascending=[True, False]),
    )
    rows = []
    profiles = []
    # Only one interval (reference ambiguity); no simultaneous CI claim.
    allowed = cfg.bootstrap_reps > 0 and cfg.assume_iid_queries and mode == "iid" and not time_col and not entity
    allowed = allowed and (design is None or (design.unit == "row" and design.order is None))
    exchangeable = (
        design is not None and design.unit == "row" and design.order is None
        if design is not None
        else mode == "iid" and not time_col and not entity
    )
    for channel, (plan, col, codes, labels) in selected.items():
        reps = cfg.bootstrap_reps if allowed and channel == "reference_ambiguity" else 0
        z = e[channel].to_numpy()
        effect, ci, nlo, nhi = evaluate_plan(
            codes[nd:], eb, z, ek, plan, cfg.min_stratum, reps, np.random.default_rng(budget.seed + 835)
        )
        pooled = np.r_[z[ek & (codes[nd:] == plan["lo"])], z[ek & (codes[nd:] == plan["hi"])]]
        sd = float(np.std(pooled)) if len(pooled) > 1 else np.nan
        null_q95 = p_perm = None
        null_basis = None
        replication = "not evaluated"
        if effect is not None:
            rng = np.random.default_rng(budget.seed + 837)
            if exchangeable:
                null = permutation_null(codes[nd:], eb, z, ek, plan, NULL_REPS, rng)
                null_basis = "context labels permuted within distance bands (exchangeable rows)"
            else:
                null, info = design_null(codes[nd:], eb, z, ek, plan, e.row_position.to_numpy(), design, NULL_REPS, rng)
                null_basis = info["null_basis"]
            if null is None:
                replication = "exploratory (no valid null: " + str(null_basis).removeprefix("withheld: ") + ")"
            else:
                test = permutation_p(effect, null)
                null_q95, p_perm = test["null_q95"], test["p"]
                d_ = effect / sd if sd > 0 else np.nan
                tier = "large" if np.isfinite(d_) and d_ >= LARGE else "modest"
                replication = f"replicated, {tier}" if test["beyond_null"] else "exploratory (not replicated)"
        rows.append(
            dict(
                channel=channel,
                context=col,
                low_bin=labels[plan["lo"]],
                high_bin=labels[plan["hi"]],
                discovery_gap=plan["discovery_gap"],
                evaluation_gap=effect,
                evaluation_low_n=nlo,
                evaluation_high_n=nhi,
                ci_low=ci[0] if ci else None,
                ci_high=ci[1] if ci else None,
                ci_status="conditional percentile 95%"
                if ci
                else "unavailable"
                if reps
                else "not requested or not eligible",
                distance_strata=len(plan["bands"]),
                evaluation_standardized_gap=effect / sd if effect is not None and sd > 0 else None,
                evaluation_null_q95=null_q95,
                evaluation_permutation_p=p_perm,
                null_basis=null_basis,
                replication=replication,
            )
        )
        for s, w in zip(plan["bands"], plan["weights"]):
            for side, v in [("low", plan["lo"]), ("high", plan["hi"])]:
                x = d[channel].to_numpy()[dk & (codes[:nd] == v) & (db == s)]
                y = z[ek & (codes[nd:] == v) & (eb == s)]
                profiles.append(
                    dict(
                        channel=channel,
                        context=col,
                        side=side,
                        bin=labels[v],
                        distance_stratum=s,
                        weight=w,
                        discovery_n=len(x),
                        discovery_mean=float(x.mean()),
                        evaluation_n=len(y),
                        evaluation_mean=float(y.mean()) if len(y) >= cfg.min_stratum else None,
                    )
                )
    t = pd.DataFrame(rows)
    r.table("ambiguity_contexts", t)
    r.table("ambiguity_context_cells", pd.DataFrame(profiles))
    rep = t[t.replication == "replicated, large"]
    modest = t[t.replication == "replicated, modest"]
    summary = (
        "; ".join(
            f"{x.context} ({x.channel.replace('_', ' ')}): held-out gap {x.evaluation_gap:.3f} "
            f"({x.evaluation_standardized_gap:.2f} SD), above its permutation null (p = {x.evaluation_permutation_p:.3f})"
            for x in rep.itertuples()
        )
        + "."
        if len(rep)
        else "No discovery-ranked context replicated with a large held-out effect; the ranking is exploratory."
    ) + (
        f" {len(modest)} context(s) replicated with a modest effect (standardized gap below {LARGE}), which can reflect "
        "neighbourhood geometry rather than missing information."
        if len(modest)
        else ""
    )
    r.add(
        "ambiguity",
        "context_contrast",
        "descriptive" if len(rep) else "inconclusive",
        "review" if len(rep) else "info",
        summary,
        {
            "replicated_channels": rep.channel.tolist(),
            "modest_channels": modest.channel.tolist(),
            "large_effect_threshold_sd": LARGE,
            "null_reps": NULL_REPS,
            "screened_context_channel_pairs": len(ranks),
            "evaluated_channels": int(t.evaluation_gap.notna().sum()),
            "bootstrap_requested": cfg.bootstrap_reps,
            "bootstrap_eligible": allowed,
            "distance_edges": edges.tolist(),
        },
        "ambiguity_contexts",
        "ambiguity_context_plot",
        "Reference ambiguity (disagreement among reference neighbours) and query excess (held-out disagreement beyond "
        "it) are separate channels. 'Replicated' means the held-out gap is beyond a permutation null (p <= 0.05, "
        "ties counted against it): context labels are moved among the same evaluation rows within fixed distance "
        "strata when rows are exchangeable, or under the inference design otherwise (whole source or entity groups, "
        "within-group or serial shifts; named in null_basis); with no valid design the context stays exploratory. "
        "It says where unexplained variation concentrates, not what is missing. The effect-size tier is separate "
        "from the decision: a replicated gap below 0.8 SD (conventionally less than large) is modest. Otherwise the "
        "ranked context is exploratory. Fixed overlapping distance strata reduce (not eliminate) geometry confounding. "
        "Interval, if "
        "present, is approximate conditional on fixed reference panels, screening and IID evaluation rows; it "
        "excludes reference uncertainty.",
    )


def replication_panels(a, b, rng):
    """Four disjoint equal-capacity reference panels; assignments target-blind."""
    n = min(len(a), len(b)) // 2
    aa = rng.permutation(a)[: 2 * n]
    bb = rng.permutation(b)[: 2 * n]
    return tuple(np.sort(x) for x in (aa[:n], bb[:n], aa[n:], bb[n:]))


def replicate_context(
    r, df, cols, X, ref, d, e, y, task, scale, a, b, mode, time_col, entity, cfg, budget, rng, source=None, design=None
):
    if not cfg.replicate_reference:
        return
    rows_exchangeable = design is None or (design.unit == "row" and design.order is None and not design.withheld)
    if mode != "iid" or time_col or entity or source is not None or not rows_exchangeable:
        r.add(
            "ambiguity",
            "reference_replication",
            "not_applicable",
            "info",
            "Four-panel replication requires an IID split without declared dependence roles (time, origin, entity "
            "or source): its context null permutes individual rows.",
        )
        return
    panels = replication_panels(a, b, rng)
    k = cfg.neighbors
    if min(map(len, panels)) < k + 1:
        r.add(
            "ambiguity",
            "reference_replication",
            "inconclusive",
            "info",
            "Insufficient reference rows for four disjoint panels.",
        )
        return
    ad, bd, ae, be = panels
    scale = float(np.std(y[np.r_[ad, bd]])) if task == "regression" else 1.0
    if not np.isfinite(scale) or scale <= 1e-10:
        r.add(
            "ambiguity", "reference_replication", "inconclusive", "info", "Collapsed discovery-reference target scale."
        )
        return
    dt, cut = panel_frame(y, d, neighbor_panels(X, ad, bd, d, k, budget, source), k, task, scale)
    et, _ = panel_frame(y, e, neighbor_panels(X, ae, be, e, k, budget, source), k, task, scale, cut)
    from .report import Report
    from dataclasses import replace

    tmp = Report("Reference replication", {})
    # Separate discovery selection; no use of evaluation-reference labels in that selection.
    # Feature scaling target-blind; regression normalization uses only discovery reference labels.
    context_scan(tmp, df, cols, ref, dt, et, task, replace(cfg, bootstrap_reps=0), budget, None, mode, None)
    r.table(
        "ambiguity_replication_positions",
        pd.DataFrame(
            [
                (name, int(i))
                for name, ix in zip(["discovery_A", "discovery_B", "evaluation_A", "evaluation_B"], panels)
                for i in ix
            ],
            columns=["panel", "row_position"],
        ),
    )
    if "ambiguity_contexts" not in tmp.tables:
        r.add(
            "ambiguity",
            "reference_replication",
            "inconclusive",
            "info",
            "No common-distance discovery context with four disjoint reference panels.",
        )
        return
    for old, new in [
        ("ambiguity_contexts", "ambiguity_replication"),
        ("ambiguity_context_cells", "ambiguity_replication_cells"),
        ("ambiguity_context_screen", "ambiguity_replication_screen"),
    ]:
        r.table(new, tmp.tables[old])
    t = tmp.tables["ambiguity_contexts"]
    r.add(
        "ambiguity",
        "reference_replication",
        "descriptive" if t.evaluation_gap.notna().any() else "inconclusive",
        "review",
        "Separate discovery and evaluation reference panels reduce reuse of reference-label patterns.",
        {
            "panel_size": len(ad),
            "regression_scale": scale if task == "regression" else None,
            "discovery_eligible": int(dt.eligible.sum()),
            "evaluation_eligible": int(et.eligible.sum()),
            "evaluated_channels": int(t.evaluation_gap.notna().sum()),
        },
        "ambiguity_replication",
        "ambiguity_context_plot",
        "Independent reference labels only under valid independent-row sampling. Different reference subsets and "
        "smaller panels change neighborhood radius. This is descriptive replication, not a formal null test. Shared "
        "target-blind encoding remains fixed; regression normalization uses discovery-reference labels.",
    )


def missing_mask_audit(
    r, df, cols, target_valid, y, task, scale, groups, ref, panels, d, e, X, cfg, budget, rng, source=None
):
    """One discovery-selected exact missingness mask; same projected geometry, no imputation."""
    if not cfg.missing_mask:
        return
    aa, bb = panels
    raw_d = sample(groups[1][target_valid[groups[1]]], budget.discovery, rng)
    raw_e = sample(groups[2][target_valid[groups[2]]], budget.evaluation, rng)
    if (len(raw_d) + len(raw_e)) * len(cols) > budget.max_bytes // 4:
        r.add("ambiguity", "missing_projection", "unsupported", "info", "Missing-mask work-array budget exceeded.")
        return
    dm = np.column_stack([missing(df[c])[raw_d] for c in cols])
    em = np.column_stack([missing(df[c])[raw_e] for c in cols])
    if not dm.any():
        r.add(
            "ambiguity",
            "missing_projection",
            "not_applicable",
            "info",
            "No missing feature entries in sampled discovery rows.",
        )
        return
    masks, counts = np.unique(dm, axis=0, return_counts=True)
    good = (masks.any(1)) & (~masks.all(1))
    if not good.any():
        r.add(
            "ambiguity",
            "missing_projection",
            "inconclusive",
            "info",
            "Sampled missing patterns have no observed feature to project.",
        )
        return
    sel = np.flatnonzero(good)[np.argmax(counts[good])]
    mask = masks[sel]
    n = int(counts[sel])
    dd = raw_d[(dm == mask).all(1)]
    ee = raw_e[(em == mask).all(1)]
    dropped = [c for c, m in zip(cols, mask) if m]
    kept = [c for c, m in zip(cols, mask) if not m]
    meta = {"missing_columns": len(dropped), "discovery_mask_rows": n, "evaluation_mask_rows": len(ee)}
    r.table("ambiguity_missing_mask", pd.DataFrame({"feature": cols, "masked": mask}))
    if min(len(dd), len(ee)) < 30:
        r.add(
            "ambiguity",
            "missing_projection",
            "inconclusive",
            "info",
            "Discovery-selected exact missing mask lacks 30 rows per partition.",
            meta,
        )
        return
    # Encoding constrained to observed columns. Same labeled complete reference panels.
    Z, valid, _, err = encode(df, kept, groups[0], budget)
    if err:
        r.add("ambiguity", "missing_projection", "unsupported", "info", "Projection unavailable: " + err, meta)
        return
    k = cfg.neighbors
    dc = d.row_position.to_numpy()
    ec = e.row_position.to_numpy()
    md = sample(dd[valid[dd]], budget.saturation_queries, rng)
    me = sample(ee[valid[ee]], budget.saturation_queries, rng)
    if min(len(md), len(me)) < 30:
        r.add(
            "ambiguity",
            "missing_projection",
            "inconclusive",
            "info",
            "Projected geometry excludes too many mask rows.",
            meta,
        )
        return

    def make(q, cut=None):
        return panel_frame(y, q, neighbor_panels(Z, aa, bb, q, k, budget, source), k, task, scale, cut)

    pd0, cut = make(dc)
    pe0, _ = make(ec, cut)
    pd1, _ = make(md, cut)
    pe1, _ = make(me, cut)
    rows = []
    # Same-row full vs projected comparisons, common full/projected support.
    for part, full, proj, inc in [("discovery", d, pd0, pd1), ("evaluation", e, pe0, pe1)]:
        common = full.eligible.to_numpy() & proj.eligible.to_numpy()
        for name, f, mask0 in [
            ("complete_full", full, common),
            ("complete_projected", proj, common),
            ("actual_missing_projected", inc, inc.eligible.to_numpy()),
        ]:
            summary = same_scope_summary(f, mask0)
            if summary["n"] < 30:
                summary = {
                    **summary,
                    **{
                        z: None
                        for z in (
                            "reference_ambiguity",
                            "query_disagreement",
                            "query_excess",
                            "within_panel_ambiguity",
                            "between_panel_ambiguity",
                        )
                    },
                }
            rows.append({"partition": part, "scope": name, "input_rows": len(f), **summary})
    t = pd.DataFrame(rows)
    r.table("ambiguity_missing_projection", t)
    r.add(
        "ambiguity",
        "missing_projection",
        "descriptive" if t.query_disagreement.notna().all() else "inconclusive",
        "review",
        "Compare full and masked geometry on the same complete rows, then actual missing rows in that projected geometry.",
        meta,
        "ambiguity_missing_projection",
        "ambiguity_missing_plot",
        "One exact mask selected on discovery. No imputation. Complete-row feature removal is a representation "
        "stress test; actual missing vs complete cohorts are not matched or causal, even with common distance "
        "support. MNAR, population shift and missing-feature value remain unidentified.",
    )


def audit_ambiguity(
    r,
    df,
    cols,
    X,
    groups,
    ref,
    dis,
    ev,
    y,
    target_valid,
    task,
    scale,
    mode,
    time_col,
    entity,
    budget,
    cfg,
    source=None,
    design=None,
):
    if cfg is None:
        return
    rng = np.random.default_rng(budget.seed + 832)
    a, b, method = reference_panels(df, ref, mode, time_col, entity, budget, rng)
    k = cfg.neighbors
    if min(len(a), len(b)) < k + 1:
        r.add(
            "ambiguity",
            "two_panel",
            "inconclusive",
            "info",
            "Too few eligible labeled rows in one disjoint reference panel.",
            {"panel_a": len(a), "panel_b": len(b), "neighbors": k, "panel_method": method},
        )
        return
    d = sample(dis, budget.saturation_queries, rng)
    e = sample(ev, budget.saturation_queries, rng)
    scales = sorted({max(5, k // 2), k, min(50, 2 * k)} & set(range(1, min(len(a), len(b)))))
    nd = neighbor_panels(X, a, b, d, max(scales), budget, source)
    ne = neighbor_panels(X, a, b, e, max(scales), budget, source)
    rows = []
    primary = None
    cache = {}
    for h in scales:
        dt, cut = panel_frame(y, d, nd, h, task, scale)
        et, _ = panel_frame(y, e, ne, h, task, scale, cut)
        if task == "classification":
            known = np.unique(y[np.r_[a, b]])
            for f in (dt, et):
                f["unseen_reference_label"] = ~np.isin(y[f.row_position.to_numpy()], known)
                f.loc[f.unseen_reference_label, "contradiction_score"] = np.nan
        cache[h] = (dt, et)
        for name, f in [("discovery", dt), ("evaluation", et)]:
            rows.append(
                dict(
                    partition=name,
                    neighbors=h,
                    input_rows=len(f),
                    boundary_ties=int(f.boundary_tie.sum()),
                    outside_support=int(f.outside_support.sum()),
                    **same_scope_summary(f, f.eligible),
                )
            )
        if h == k:
            primary = dt, et
    dt, et = primary
    # Additional per-scale common support table, not changing cohort masquerading as scale effect.
    dcommon = np.ones(len(d), bool)
    ecommon = np.ones(len(e), bool)
    for h in scales:
        dx, ex = cache[h]
        dcommon &= dx.eligible.to_numpy()
        ecommon &= ex.eligible.to_numpy()
    common = []
    for h in scales:
        dx, ex = cache[h]
        for part, f, mask in [("discovery", dx, dcommon), ("evaluation", ex, ecommon)]:
            common.append(dict(partition=part, neighbors=h, **same_scope_summary(f, mask)))
    r.table("ambiguity_scales", pd.DataFrame(rows))
    r.table("ambiguity_scale_common", pd.DataFrame(common))
    r.table(
        "ambiguity_panel_positions",
        pd.DataFrame([(p, int(i)) for p, ix in [("A", a), ("B", b)] for i in ix], columns=["panel", "row_position"]),
    )
    r.table("ambiguity_rows", et)
    r.table(
        "ambiguity_components",
        pd.DataFrame(
            [
                dict(partition=name, **same_scope_summary(f, f.eligible))
                for name, f in [("discovery", dt), ("evaluation", et)]
            ]
        ),
    )
    metrics = {
        "neighbors": k,
        "panel_a": len(a),
        "panel_b": len(b),
        "panel_method": method,
        "discovery_n": len(dt),
        "evaluation_n": len(et),
        "discovery_eligible": int(dt.eligible.sum()),
        "evaluation_eligible": int(et.eligible.sum()),
        "evaluation_common_scale_n": int(ecommon.sum()),
        **{x: v for x, v in same_scope_summary(et, et.eligible).items() if x != "n"},
    }
    if task == "classification":
        metrics["concordant_contradictions"] = int((et.contradiction_score >= 0.8).sum())
        metrics["contradiction_threshold"] = 0.8
    r.add(
        "ambiguity",
        "two_panel",
        "descriptive" if et.eligible.sum() >= 30 else "inconclusive",
        "review",
        "Cross-panel reference disagreement and query disagreement estimated separately on supported, untied anchors.",
        metrics,
        "ambiguity_rows",
        "ambiguity_scatter",
        "Disjoint panels are not necessarily independent. High reference ambiguity means local target variation "
        "under the selected metric; high query excess or concordant contradiction warrants review, not relabeling. "
        "No noise floor, identifiable missing-feature fraction or causal decomposition.",
    )
    r.add(
        "ambiguity",
        "reference_components",
        "descriptive" if et.eligible.sum() >= 30 else "inconclusive",
        "info",
        "Exact empirical cross-panel contrast identity: within-panel diversity plus between-panel difference.",
        {"evaluation_eligible": int(et.eligible.sum())},
        "ambiguity_components",
        "ambiguity_components_plot",
        "Regression uses half normalized empirical within-panel variances plus half squared panel mean difference; "
        "classification uses mean empirical Gini diversity plus half squared class-probability vector difference. "
        "This is an empirical identity, not a causal variance decomposition, noise floor or unbiased conditional "
        "variance estimator.",
    )
    r.add(
        "ambiguity",
        "scale_sensitivity",
        "descriptive" if ecommon.sum() >= 30 else "inconclusive",
        "info",
        "Neighborhood-size sensitivity on the same supported anchors across scales.",
        {"evaluation_common_n": int(ecommon.sum()), "scales": scales},
        "ambiguity_scale_common",
        "ambiguity_scale_plot",
        "Changing radius changes the estimand; common coverage is shown. Not a lower bound on prediction error.",
    )
    if min(dt.eligible.sum(), et.eligible.sum()) >= 30:
        context_scan(r, df, cols, groups[0], dt, et, task, cfg, budget, time_col, mode, entity, design)
    replicate_context(
        r,
        df,
        cols,
        X,
        groups[0],
        d,
        e,
        y,
        task,
        scale,
        a,
        b,
        mode,
        time_col,
        entity,
        cfg,
        budget,
        np.random.default_rng(budget.seed + 836),
        source,
        design,
    )
    missing_mask_audit(
        r, df, cols, target_valid, y, task, scale, groups, ref, (a, b), dt, et, X, cfg, budget, rng, source
    )
