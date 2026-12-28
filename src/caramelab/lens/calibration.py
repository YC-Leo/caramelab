"""Held-out, discovery-screened, marginal/joint dependence randomization tests.

Holm correction covers the entire selected family including unsupported tests.
No conditional relevance, interaction-specific, missingness mechanism, or
causal null is tested. Exchangeability is an explicit user assumption.
"""

import numpy as np
import pandas as pd
from .information import discretize
from .schema import missing, datetime_values


def holm(p):
    p = np.asarray(p, float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("invalid p-values")
    order = np.argsort(p, kind="stable")
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def arrange(df, groups, split_mode, time_col, entity, cfg, budget, source=None):
    """Return ordered evaluation positions and equal block size or abstention."""
    a, b, c = groups
    c = np.asarray(c)
    if cfg.mode == "iid":
        if split_mode != "iid" or time_col or entity or source:
            return None, None, "IID calibration conflicts with declared dependence (time, entity or source) or split."
        rng = np.random.default_rng(budget.seed + 783)
        if len(c) > budget.evaluation:
            c = np.sort(rng.choice(c, budget.evaluation, replace=False))
        return c, 1, None
    if cfg.mode == "blocks":
        if split_mode != "forward" or not time_col or entity:
            return None, None, "Time-block calibration requires a single time series and forward split."
        t = datetime_values(df[time_col], time_col).iloc[c]
        order = np.argsort(t.to_numpy(), kind="stable")
        c = c[order]
        t = t.iloc[order]
        delta = np.diff(t.astype("int64").to_numpy())
        if not len(delta) or delta.min() <= 0 or not np.all(delta == delta[0]):
            return (
                None,
                None,
                "Evaluation timestamps must be unique and regularly spaced; gaps cannot be silently removed.",
            )
        size = cfg.block_size
        if len(c) % size:
            return (
                None,
                None,
                "Evaluation must contain an integer number of complete equal-length blocks; no silent trimming.",
            )
    else:
        if split_mode not in ("group", "group_forward") or not entity or not time_col:
            return (
                None,
                None,
                "Whole-group calibration requires disjoint entity partitions and explicit within-entity time order.",
            )
        t = datetime_values(df[time_col], time_col)
        local = pd.DataFrame({"pos": c, "entity": df[entity].iloc[c].to_numpy(), "time": t.iloc[c].to_numpy()})
        chunks = []
        profiles = []
        for _, g in local.groupby("entity", sort=False):
            g = g.sort_values("time", kind="stable")
            times = g.time.astype("int64").to_numpy()
            if len(times) < 2 or (np.diff(times) <= 0).any():
                return None, None, "Entity trajectories require unique ordered times."
            profiles.append(times - times[0])
            chunks.append(g.pos.to_numpy())
        if not chunks or any(not np.array_equal(x, profiles[0]) for x in profiles):
            return None, None, "Entity trajectories differ in size or relative timing; no row shuffle fallback."
        size = len(chunks[0])
        c = np.concatenate(chunks)
    if len(c) // size < 8:
        return None, None, "Fewer than eight exchangeable units; descriptive evidence only."
    if len(c) > budget.evaluation:
        return None, None, "Evaluation exceeds budget; structured units are never subsampled silently."
    return c, size, None


def permutations(y, size, count, rng):
    """Uniform random permutations with replacement of whole equal-length units."""
    y = np.asarray(y, int)
    if size < 1 or len(y) % size:
        raise ValueError("invalid block size")
    units = y.reshape(-1, size)
    return np.stack([units[rng.permutation(len(units))].ravel() for _ in range(count)])


def statistic(x, y):
    """Cramer's V on fixed categorical codes; raw descriptive effect."""
    _, x = np.unique(x, return_inverse=True)
    _, y = np.unique(y, return_inverse=True)
    nx = x.max() + 1
    ny = y.max() + 1
    if min(nx, ny) < 2:
        return 0.0
    obs = np.bincount(x * ny + y, minlength=nx * ny).reshape(nx, ny)
    exp = np.outer(obs.sum(1), obs.sum(0)) / len(x)
    return float(np.sqrt(np.sum((obs - exp) ** 2 / exp) / (len(x) * min(nx - 1, ny - 1))))


def null_effects(x, y, ys, max_bytes):
    _, x = np.unique(x, return_inverse=True)
    nx = x.max() + 1
    ny = int(y.max() + 1)
    # y is recoded globally before this function; every permutation has same margins.
    exp = np.outer(np.bincount(x, minlength=nx), np.bincount(y, minlength=ny)) / len(x)
    cells = nx * ny
    effects = []
    # Bound temporary index/count/float arrays; every chunk shares the same target margins.
    chunk = max(1, min(32, max_bytes // max(32 * (len(y) + cells), 1)))
    for i in range(0, len(ys), chunk):
        yp = ys[i : i + chunk]
        k = len(yp)
        idx = x[None, :] * ny + yp + np.arange(k)[:, None] * cells
        obs = np.bincount(idx.ravel(), minlength=k * cells).reshape(k, nx, ny)
        v = np.sum((obs - exp) ** 2 / exp, axis=(1, 2)) / (len(x) * min(nx - 1, ny - 1))
        effects.extend(np.sqrt(v))
    return np.asarray(effects)


def audit_calibration(r, df, cols, target, task, groups, split_mode, time_col, entity, budget, cfg, source=None):
    if cfg is None:
        return

    def stop(msg, status="unsupported"):
        r.add(
            "calibration",
            "heldout_family",
            status,
            "info",
            msg,
            {"mode": cfg.mode, "assume_exchangeable": cfg.assume_exchangeable},
            guidance="No p-values computed. Resolve the assumptions or retain descriptive evidence.",
        )

    if target is None:
        return stop("No target supplied; this calibration family is supervised only.", "not_applicable")
    if not cfg.assume_exchangeable:
        return stop("Exchangeability not affirmatively declared; descriptive evidence only.")
    e, size, err = arrange(df, groups, split_mode, time_col, entity, cfg, budget, source)
    if err:
        return stop(err)
    a, b, _ = groups
    rng = np.random.default_rng(budget.seed + 784)
    d = np.sort(rng.choice(b, budget.discovery, replace=False)) if len(b) > budget.discovery else np.asarray(b)
    ix = np.r_[d, e]
    nd = len(d)
    if len(ix) * len(cols) * 8 > budget.max_bytes // 2:
        return stop("Binned work-array budget exceeded.")
    y, yl = discretize(df[target], a, ix, bins=6, categorical=task == "classification", max_levels=budget.max_classes)
    if y is None:
        return stop("Reference target lacks supported bin/class variation.", "inconclusive")
    dg = y[:nd] >= 0
    eg = y[nd:] >= 0
    if size > 1 and not eg.all():
        return stop(
            "Structured evaluation has missing or reference-unseen target labels; no silent unit fragmentation."
        )
    if min(dg.sum(), eg.sum()) < 100:
        return stop("Fewer than 100 supported target rows in discovery or evaluation.", "inconclusive")
    yd = y[:nd][dg]
    ye = y[nd:][eg]
    if min(len(np.unique(yd)), len(np.unique(ye))) < 2:
        return stop("Target variation collapsed in a screening or evaluation partition.", "inconclusive")
    _, ye = np.unique(ye, return_inverse=True)
    # Iid exclusion is on supported target status only; conditional exchangeability still required.
    if cfg.permutations * len(ye) * 8 > budget.max_bytes // 2:
        return stop("Permutation matrix exceeds half the work-array budget; reduce permutations or evaluation budget.")
    pool = {}
    miss = []
    marg = []
    scope = []
    for col in cols:
        x, labels = discretize(df[col], a, ix)
        mask = missing(df[col])[ix].astype(int)
        if np.unique(mask[:nd][dg]).size > 1:
            miss.append((statistic(mask[:nd][dg], yd), col, mask))
        if x is None:
            scope.append(
                {
                    "feature": col,
                    "binned_supported": False,
                    "missingness_varies_discovery": bool(np.unique(mask[:nd][dg]).size > 1),
                }
            )
            continue
        # One reference-defined missing/unseen state, never pairwise deletion.
        x = x.copy()
        x[x < 0] = len(labels)
        pool[col] = (x, len(labels) + 1)
        scope.append(
            {
                "feature": col,
                "binned_supported": True,
                "missingness_varies_discovery": bool(np.unique(mask[:nd][dg]).size > 1),
            }
        )
        if np.unique(x[:nd][dg]).size > 1:
            marg.append((statistic(x[:nd][dg], yd), col, x))

    def select(items, top, kind):
        return [(kind, col, None, x, s) for s, col, x in sorted(items, key=lambda z: (-z[0], z[1]))[:top]]

    tests = select(marg, cfg.marginal_top, "marginal") + select(miss, cfg.missing_top, "missing_indicator")
    # Existing pair screen is discovery-only, based on excess information.
    # Its rankings are not a calibrated interaction-specific test.
    screen = r.tables.get("interaction_discovery")
    if screen is not None and cfg.pair_top:
        count = 0
        for z in screen.itertuples():
            if z.feature_a not in pool or z.feature_b not in pool:
                continue
            x, nx = pool[z.feature_a]
            w, nw = pool[z.feature_b]
            joint = x * nw + w
            if np.unique(joint[:nd][dg]).size < 2:
                continue
            tests.append(("joint_dependence", z.feature_a, z.feature_b, joint, statistic(joint[:nd][dg], yd)))
            count += 1
            if count >= cfg.pair_top:
                break
    r.table("calibration_screen_scope", pd.DataFrame(scope))
    if not tests:
        return stop("No supported discovery-selected hypotheses.", "inconclusive")
    # All family members are determined before evaluation effects are calculated.
    ys = permutations(ye, size, cfg.permutations, rng)
    result = []
    for kind, x, z, v, ds in tests:
        xx = v[nd:][eg]
        valid = np.unique(xx).size > 1
        row = {
            "kind": kind,
            "feature_a": x,
            "feature_b": z,
            "discovery_v": ds,
            "evaluation_n": len(ye),
            "evaluation_v": None,
            "null_median_v": None,
            "null_q95_v": None,
            "exceedances": None,
            "p_raw": None,
            "test_status": "unsupported",
        }
        if valid:
            obs = statistic(xx, ye)
            null = null_effects(xx, ye, ys, budget.max_bytes // 4)
            # Conservative numerical tie handling.
            k = int(np.sum(null >= obs - 1e-12))
            row.update(
                evaluation_v=obs,
                null_median_v=float(np.median(null)),
                null_q95_v=float(np.quantile(null, 0.95)),
                exceedances=k,
                p_raw=(k + 1) / (len(null) + 1),
                test_status="tested",
            )
        result.append(row)
    t = pd.DataFrame(result)
    t["holm_input"] = pd.to_numeric(t.p_raw, errors="coerce").fillna(1.0)
    t["p_holm"] = holm(t.holm_input)
    t.loc[t.test_status != "tested", "p_holm"] = np.nan
    t["reject_holm"] = (t.p_holm <= cfg.alpha) & (t.test_status == "tested")
    r.table("calibration_tests", t)
    m = len(t)
    tested = int(t.test_status.eq("tested").sum())
    reject = int(t.reject_holm.sum())
    metrics = {
        "mode": cfg.mode,
        "assume_exchangeable": True,
        "permutations": cfg.permutations,
        "family_size": m,
        "tested": tested,
        "rejected": reject,
        "alpha": cfg.alpha,
        "minimum_p": 1 / (cfg.permutations + 1),
        "first_holm_threshold": cfg.alpha / m,
        "resolution_can_reject": 1 / (cfg.permutations + 1) <= cfg.alpha / m,
        "discovery_n": int(dg.sum()),
        "evaluation_n": len(ye),
        "evaluation_target_excluded": int((~eg).sum()),
        "exchangeable_units": len(ye) // size,
        "unit_size": size,
        "features_screened": len(cols),
        "marginal_screened": len(marg),
        "missing_screened": len(miss),
        "pair_screened": int(len(screen)) if screen is not None else 0,
        "null": (
            "Independence of screened binned feature state (or joint state or missing indicator) and binned target "
            "at the exchangeable-unit level; for structured data the null is invariance under reassigning entire "
            "target vectors to fixed feature trajectories, conditional on screening."
        ),
    }
    r.add(
        "calibration",
        "heldout_family",
        "measured" if tested else "inconclusive",
        "review" if reject else "info",
        f"{reject}/{m} discovery-selected hypotheses reject after Holm correction at alpha={cfg.alpha:g}; {tested} tested.",
        metrics,
        "calibration_tests",
        "calibration_plot",
        "Conditional on fixed screening partitions and valid unit exchangeability. Not conditional feature "
        "relevance, interaction-specific significance, causation, label error or sufficiency. Non-rejection does "
        "not establish independence. Family covers selected tests only; unsupported members contribute a "
        "conservative 1 to Holm adjustment, but have no computed p-value. Other descriptive findings are not "
        "calibrated. Null q95 is a pointwise reference, not a confidence interval or Holm threshold.",
    )
