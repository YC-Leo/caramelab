"""Marginal relevance, and reference/evaluation stability with a sampling yardstick named by its basis.

Effects are always reported as plain descriptive statistics. Whether an effect is "beyond sampling variation" is a
separate judgement that needs a sampling model; see ``inference.py`` for how the basis is chosen and when the
yardstick is withheld.
"""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, norm

from .inference import KS, TV, Gap, assignments, bootstrap_units, membership_batches, max_t_family, stable_seed
from .inference import unit_layout
from .schema import numeric, finite, missing, cat
from .statistics import frac, safe_corr, eta, tv

CATEGORIES = ("unsupported", "below_threshold", "within_bound", "beyond_bound", "bound_unavailable", "bound_withheld")


def relationship_effect(kind, v, yy, idx):
    """The effect statistic of one feature-target relationship on the given rows (None when unsupported)."""
    if kind == "Spearman":
        return safe_corr(v[idx], yy[idx])
    if kind == "eta_squared_feature_by_class":
        return eta(v[idx], yy[idx])
    if kind == "eta_squared_target_by_feature":
        return eta(yy[idx], v[idx])
    if kind == "Cramer_V" and len(idx) >= 30:
        tab = pd.crosstab(v[idx], yy[idx]).to_numpy()
        N = tab.sum()
        ex = tab.sum(1)[:, None] * tab.sum(0)[None, :] / N
        if min(tab.shape) >= 2:
            return float(np.sqrt(((tab - ex) ** 2 / ex).sum() / (N * min(tab.shape[0] - 1, tab.shape[1] - 1))))
    return None


def effect_kind(s, task, v, yy, ii, max_levels=50):
    """Effect statistic for a feature-target pair; eligibility uses reference rows only."""
    if numeric(s) and task == "regression":
        return "Spearman"
    if numeric(s) and task == "classification":
        return "eta_squared_feature_by_class"
    levels = pd.Series(v[ii]).nunique()
    if task == "regression" and levels <= max_levels:
        return "eta_squared_target_by_feature"
    if task == "classification" and levels <= max_levels and len(ii) >= 30:
        if levels >= 2 and pd.Series(yy[ii]).nunique() >= 2:
            return "Cramer_V"
    return "unsupported"


def _groups(codes):
    order = np.argsort(codes, kind="stable")
    cuts = np.flatnonzero(np.diff(codes[order])) + 1
    return np.split(order, cuts)


def unit_bootstrap_se(kind, v, yy, idx, units, reps, rng):
    """Standard error of an effect from resampling whole units (rows when every row is its own unit)."""
    parts = _groups(units)
    if len(parts) < 2:
        return None, 0
    draws = []
    for _ in range(reps):
        pick = rng.integers(0, len(parts), len(parts))
        rows = idx[np.concatenate([parts[i] for i in pick])]
        x = relationship_effect(kind, v, yy, rows)
        if x is not None and np.isfinite(x):
            draws.append(x)
    if len(draws) < 0.8 * reps:
        return None, len(parts)
    return float(np.std(draws, ddof=1)), len(parts)


def shift_family(df, cols, a, c, prepared, sampling, cfg, budget):
    """Single-step maxT (permutation-studentized) over every eligible distribution and missing-rate cue.

    Returns (results, info)."""
    info = {"basis": sampling.basis, "basis_description": sampling.description, "permutations": 0}
    if sampling.basis == "undeclared":
        info["status"] = "withheld"
        info["reason"] = "sampling unit not declared for explicit partitions"
        return None, info
    pool, inv, n_ref_units = unit_layout(sampling, a, c)
    if n_ref_units is None:
        info["status"] = "unavailable"
        info["reason"] = "the same unit appears in reference and evaluation rows"
        return None, info
    n_units = int(inv.max()) + 1
    ways = assignments(n_units, n_ref_units)
    info.update(units=n_units, reference_units=n_ref_units, distinct_assignments=ways if ways < 10**12 else ">1e12")
    if ways < cfg.min_assignments:
        info["status"] = "unavailable"
        info["reason"] = (
            f"too few independent units ({n_units}; {ways} possible assignments, need {cfg.min_assignments})"
        )
        return None, info
    members = np.zeros(len(pool), bool)
    members[: len(a)] = True
    family = []  # (feature, cue, statistic object, pool mask)
    for name, kind, miss in prepared:
        mask = ~miss[pool]
        if kind is not None:
            values = df[name]
            if numeric(values):
                obj = KS(finite(values)[pool][mask])
            else:
                obj = TV(pd.factorize(cat(values).to_numpy()[pool][mask])[0])
            family.append((name, "distribution", obj, mask))
        if 0 < miss[pool].sum() < len(pool):
            family.append((name, "missing_gap", Gap(miss[pool]), None))
    if not family:
        info["status"] = "unavailable"
        info["reason"] = "no eligible cue"
        return None, info
    cells = cfg.permutations * sum(len(pool) if m is None else int(m.sum()) for _, _, _, m in family)
    info["work_cells"] = int(cells)
    if cells > budget.max_permutation_cells:
        info["status"] = "unavailable"
        info["reason"] = f"work budget: {cells:,} cells exceed max_permutation_cells {budget.max_permutation_cells:,}"
        return None, info
    # 8-byte cumulative counts dominate; keep a batch well inside the working-memory budget.
    batch = int(max(1, min(cfg.permutations, budget.max_bytes // (32 * len(pool)))))
    rng = np.random.default_rng(stable_seed(budget.seed, "shift-family"))

    def stats(member):
        return np.column_stack([f(member if m is None else member[:, m]) for _, _, f, m in family])

    observed = stats(members[None, :])[0]
    perms = np.vstack([stats(mb) for mb in membership_batches(inv, n_ref_units, n_units, cfg.permutations, batch, rng)])
    adj, bound = max_t_family(observed, perms, cfg.family_level)
    info.update(
        status="computed",
        permutations=cfg.permutations,
        family_size=int(np.isfinite(adj).sum()),
        family_resolution=1 / (cfg.permutations + 1),
        method="single-step maxT on permutation-studentized statistics",
    )
    return {
        (nm, cue): (float(adj[i]), float(bound[i])) for i, (nm, cue, _, _) in enumerate(family) if np.isfinite(adj[i])
    }, info


def categorize(value, threshold, result, info, level):
    if value is None or not np.isfinite(value):
        return "unsupported", None, None
    if abs(value) < threshold:
        return "below_threshold", (result or (None, None))[0], (result or (None, None))[1]
    if info["status"] == "withheld":
        return "bound_withheld", None, None
    if result is None:
        return "bound_unavailable", None, None
    adj, bound = result
    return ("beyond_bound" if adj <= level else "within_bound"), adj, bound


def audit_relevance(r, df, cols, target, task, a, c, sampling, cfg, budget, shift=True, relevance=True):
    """Feature effect sizes are not conditional associations or significance."""
    rel, dr, relationships, prepared = [], [], [], []
    if target is not None:
        y0 = df[target]
        ym = missing(y0)
        yy = finite(y0) if task == "regression" else cat(y0).to_numpy()
    for n in cols:
        s = df[n]
        m = missing(s)
        v = finite(s) if numeric(s) else cat(s).to_numpy()
        aa, cc = a[~m[a]], c[~m[c]]
        effect = None
        if min(len(aa), len(cc)) >= 30:
            effect = float(ks_2samp(v[aa], v[cc]).statistic) if numeric(s) else tv(v[aa], v[cc])
        prepared.append((n, None if effect is None else "distribution", m))
        novel = None
        if not numeric(s) and len(cc):
            novel = float((~pd.Series(v[cc]).isin(set(v[aa]))).mean())
        dr.append(
            {
                "feature": n,
                "metric": "KS" if numeric(s) else "TV",
                "effect": effect,
                "missing_gap": frac(m[c]) - frac(m[a]),
                "novel_level_rate": novel,
                "reference_n": len(aa),
                "evaluation_n": len(cc),
            }
        )
        if target:
            ii = a[~(m[a] | ym[a])]
            kind = effect_kind(s, task, v, yy, ii)
            score = relationship_effect(kind, v, yy, ii) if kind != "unsupported" else None
            if score is None:
                kind = "unsupported" if kind == "Cramer_V" else kind
            rel.append({"feature": n, "metric": kind, "effect": score, "n": len(ii)})
            jj = c[~(m[c] | ym[c])]
            curr = relationship_effect(kind, v, yy, jj) if kind != "unsupported" else None
            relationships.append(
                {
                    "feature": n,
                    "metric": kind,
                    "reference_effect": score,
                    "evaluation_effect": curr,
                    "effect_change": curr - score if curr is not None and score is not None else None,
                    "reference_n": len(ii),
                    "evaluation_n": len(jj),
                    "_v": v,
                    "_ii": ii,
                    "_jj": jj,
                }
            )

    if shift:
        shift_tables(r, df, cols, a, c, prepared, dr, sampling, cfg, budget)
    if not target:
        if relevance:
            r.add("relevance", "marginal_association", "not_applicable", "info", "Target not supplied.")
        return
    if relevance:
        re = pd.DataFrame(rel)
        r.table("relevance", re)
        r.add(
            "relevance",
            "marginal_association",
            "descriptive" if re.effect.notna().any() else "inconclusive",
            "info",
            "Reference-only marginal effects by feature type.",
            {"features_with_effect": int(re.effect.notna().sum())},
            "relevance",
            "relevance_bar",
            "Do not compare unlike effect statistics as if on a common scale; missing or weak marginal association "
            "does not imply no joint signal. Effect type and category eligibility use reference rows only.",
        )
    if shift:
        relationship_shift(r, relationships, yy, sampling, cfg, budget)


def shift_tables(r, df, cols, a, c, prepared, dr, sampling, cfg, budget):
    results, info = shift_family(df, cols, a, c, prepared, sampling, cfg, budget)
    d = pd.DataFrame(dr)
    for col in ("effect", "novel_level_rate"):
        d[col] = pd.to_numeric(d[col], errors="coerce")
    shift_cat, gap_cat, adj_s, bound_s, adj_g, bound_g = [], [], [], [], [], []
    for row in d.itertuples():
        k, p, b = categorize(
            row.effect, cfg.threshold, (results or {}).get((row.feature, "distribution")), info, cfg.family_level
        )
        shift_cat.append(k)
        adj_s.append(p)
        bound_s.append(b)
        res = (results or {}).get((row.feature, "missing_gap"))
        k, p, b = categorize(row.missing_gap, cfg.missing_gap_threshold, res, info, cfg.family_level)
        if k == "bound_unavailable" and results is not None and res is None:
            k = "below_threshold"  # constant missingness in the pool cannot differ between partitions
        gap_cat.append(k)
        adj_g.append(p)
        bound_g.append(b)
    d["shift_category"] = shift_cat
    d["threshold"] = cfg.threshold
    d["family_adjusted_p"] = pd.to_numeric(pd.Series(adj_s, dtype=object), errors="coerce").to_numpy()
    d["no_shift_bound"] = pd.to_numeric(pd.Series(bound_s, dtype=object), errors="coerce").to_numpy()
    d["missing_gap_category"] = gap_cat
    d["missing_gap_adjusted_p"] = pd.to_numeric(pd.Series(adj_g, dtype=object), errors="coerce").to_numpy()
    d["missing_gap_bound"] = pd.to_numeric(pd.Series(bound_g, dtype=object), errors="coerce").to_numpy()
    d["flag"] = (d.shift_category.eq("beyond_bound") | d.missing_gap_category.eq("beyond_bound")).to_numpy(bool)
    unassessed = d.shift_category.isin(["bound_unavailable", "bound_withheld"]) | d.missing_gap_category.isin(
        ["bound_unavailable", "bound_withheld"]
    )
    r.table("stability", d)
    counts = {k: int((d.shift_category == k).sum() + (d.missing_gap_category == k).sum()) for k in CATEGORIES}
    r.add(
        "stability",
        "marginal_shift",
        "descriptive" if d.effect.notna().any() else "inconclusive",
        "warning" if d.flag.any() else "review" if unassessed.any() else "info",
        f"{int(d.flag.sum())} feature(s) shift beyond sampling variation; {int(unassessed.sum())} reach a practical "
        f"threshold without an assessed sampling range."
        + (f" Range not assessed: {info['reason']}." if unassessed.any() and info.get("reason") else ""),
        {
            "flags": int(d.flag.sum()),
            "threshold_met_unassessed": int(unassessed.sum()),
            "ks_or_tv_threshold": cfg.threshold,
            "missing_gap_threshold": cfg.missing_gap_threshold,
            "family_level": cfg.family_level,
            "family": "all eligible distribution and missing-rate cues (single-step maxT on permutation-studentized statistics)",
            "p_value_meaning": "conditional randomization p-value given the observed rows and the sampling basis, "
            "adjusted over the family; Monte Carlo over the stated permutations, not a population-level test",
            "permutations": cfg.permutations,
            "minimum_attainable_p": 1 / (cfg.permutations + 1),
            "monte_carlo_se_at_family_level": float(
                np.sqrt(cfg.family_level * (1 - cfg.family_level) / cfg.permutations)
            ),
            "estimand": "difference between reference and evaluation marginal distributions",
            "cue_counts": counts,
            **{f"sampling_{k}": v for k, v in info.items()},
        },
        "stability",
        "drift_bar",
        "Effects are descriptive. A cue is flagged only when it reaches the practical threshold and exceeds the "
        "family-wise permutation bound for the sampling basis shown. The bound is exact only when CarameLens "
        "randomized the partitions; time-block bounds are approximate; without a declared sampling unit the bound "
        "is withheld, which is not evidence of stability. Marginal drift is not concept drift.",
    )


def relationship_shift(r, relationships, yy, sampling, cfg, budget):
    tested = [x for x in relationships if x["effect_change"] is not None]
    level = cfg.family_level / max(len(tested), 1)
    z = norm.ppf(1 - level / 2)
    rows = []
    for x in relationships:
        change = x["effect_change"]
        cat_, bound, units = "unsupported", None, None
        if change is not None:
            if abs(change) < cfg.threshold:
                cat_ = "below_threshold"
            elif sampling.basis == "undeclared" or sampling.dependence:
                cat_ = "bound_withheld"
            else:
                rng = np.random.default_rng(stable_seed(budget.seed, "relationship", x["feature"]))
                ses, units = [], []
                for idx in (x["_ii"], x["_jj"]):
                    se, k = unit_bootstrap_se(
                        x["metric"], x["_v"], yy, idx, bootstrap_units(sampling, idx), cfg.bootstrap_reps, rng
                    )
                    ses.append(se if k >= cfg.min_units else None)
                    units.append(k)
                if None in ses:
                    cat_ = "bound_unavailable"
                else:
                    bound = float(z * np.hypot(*ses))
                    cat_ = "beyond_bound" if abs(change) > bound else "within_bound"
        rows.append(
            {
                **{k: v for k, v in x.items() if not k.startswith("_")},
                "change_category": cat_,
                "no_change_bound": bound,
                "bootstrap_units": None if units is None else min(units),
            }
        )
    rs = pd.DataFrame(rows)
    for col in ("effect_change", "no_change_bound"):
        rs[col] = pd.to_numeric(rs[col], errors="coerce")
    rs["flag"] = rs.change_category.eq("beyond_bound").to_numpy(bool)
    unassessed = rs.change_category.isin(["bound_unavailable", "bound_withheld"])
    r.table("relationship_shift", rs)
    r.add(
        "stability",
        "relationship_shift",
        "descriptive" if rs.effect_change.notna().any() else "inconclusive",
        "warning" if rs.flag.any() else "review" if unassessed.any() else "info",
        f"{int(rs.flag.sum())} marginal feature-target relationships change beyond their approximate sampling range; "
        f"{int(unassessed.sum())} reach the threshold without an assessed range.",
        {
            "flags": int(rs.flag.sum()),
            "threshold": cfg.threshold,
            "threshold_met_unassessed": int(unassessed.sum()),
            "family_level": cfg.family_level,
            "family": f"Bonferroni over {len(tested)} tested relationships (approximate, normal bound)",
            "bootstrap_reps": cfg.bootstrap_reps,
            "minimum_units": cfg.min_units,
            "sampling_basis": sampling.basis,
            "bound_withheld_reason": sampling.dependence
            or ("explicit partitions without a declared sampling unit" if sampling.basis == "undeclared" else None),
            "category_counts": {k: int((rs.change_category == k).sum()) for k in CATEGORIES},
        },
        "relationship_shift",
        "relationship_bar",
        "Unadjusted effect changes may reflect different class proportions or covariate distributions; they are "
        "not evidence of concept drift by themselves. The bound uses bootstrap standard errors that resample the "
        "sampling units (rows, entities or time blocks); it is approximate and not an error-rate guarantee. An "
        "unavailable bound (too few units, or the effect undefined in resamples) is not 'within range'. A withheld bound "
        "(rows the roles declare dependent but the split treats as independent) has no range at all.",
    )
