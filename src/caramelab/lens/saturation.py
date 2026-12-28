"""Bounded full-reference rematching on measured candidate groups.
No fitted predictor. Discovery selects a path; evaluation never chooses stages.
Equal block squared-distance weighting is a diagnostic assumption, not optimal.
"""

import itertools
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from .geometry import encode
from .statistics import loss
from .information import discretize
from .schema import datetime_values


def subsample(ix, cap, rng):
    return np.sort(rng.choice(ix, cap, replace=False)) if len(ix) > cap else np.sort(ix)


def block_distance(z, q, ref):
    return cdist(z[q], z[ref], metric="sqeuclidean") / z.shape[1]


def match(matrix, y, q, ref, task, scale, blocks=1.0):
    """Exact stable full reference rematch, five matches plus boundary tie."""
    order = np.argsort(matrix, axis=1, kind="stable")[:, :6]
    values = np.take_along_axis(matrix, order, axis=1) / blocks
    tie = np.isclose(values[:, 4], values[:, 5], rtol=1e-9, atol=1e-12)
    local = loss(y, q, ref[order[:, :5]], task, scale).mean(1)
    return local, np.sqrt(np.maximum(values[:, :5], 0)).mean(1), tie, order[:, :5]


def _stage_row(step, chosen, selected, d, e, current_d, current_e, baseline_d, baseline_e):
    return {
        "stage": step,
        "added_groups": " + ".join(chosen) if chosen else "baseline",
        "groups_total": len(selected),
        "discovery_loss": float(d[0].mean()),
        "evaluation_loss": float(e[0].mean()),
        "discovery_incremental_gain": float(current_d - d[0].mean()),
        "evaluation_incremental_gain": float(current_e - e[0].mean()),
        "discovery_cumulative_gain": float(baseline_d - d[0].mean()),
        "evaluation_cumulative_gain": float(baseline_e - e[0].mean()),
        "discovery_boundary_ties": float(d[2].mean()),
        "evaluation_boundary_ties": float(e[2].mean()),
        "evaluation_outside_discovery_distance": float((e[1] > np.quantile(d[1], 0.95)).mean()),
    }


def audit_saturation(r, X, df, candidate_features, cg, a, ref, dis, ev, y, task, scale, budget, time_col=None):
    old = r.tables.get("candidate_evidence")
    if old is None or not old.status.eq("descriptive").any():
        r.add("candidate_information", "saturation", "unsupported", "info", "No supported measured candidate group.")
        return
    eligible = old[old.status == "descriptive"].sort_values("matched_contrast", ascending=False, kind="stable")
    # cache memory estimate incl base, active groups, combined arrays and sort index
    cap = min(budget.saturation_groups, 12, len(eligible))
    rng = np.random.default_rng(budget.seed + 503)
    nr = min(len(ref), budget.saturation_reference)
    nq = min(budget.saturation_queries, max(0, budget.max_bytes // (16 * nr * (cap + 6) * 2)))
    if nq < 30 or nr < 30:
        r.add(
            "candidate_information",
            "saturation",
            "unsupported",
            "info",
            "Full rematch cache exceeds work-array budget.",
        )
        return
    rr = subsample(ref, nr, rng)
    dd = subsample(dis, nq, rng)
    ee = subsample(ev, nq, rng)
    # Original reference scaling. Eligibility is checked without target values.
    # Legacy gate already requires common complete support across original scope.
    accepted = {}
    rejected = []
    pos = np.r_[rr, dd, ee]
    for name in eligible.candidate.head(cap):
        z, valid, _, err = encode(candidate_features, cg[name], a, budget)
        if err or not valid[pos].all():
            rejected.append(name)
            continue
        accepted[name] = (block_distance(z, dd, rr), block_distance(z, ee, rr))
    if not accepted:
        r.add(
            "candidate_information",
            "saturation",
            "unsupported",
            "info",
            "No selected candidate group could be encoded on common scope.",
        )
        return
    base_d = block_distance(X, dd, rr)
    base_e = block_distance(X, ee, rr)
    md = base_d.copy()
    me = base_e.copy()
    d0 = match(md, y, dd, rr, task, scale)
    e0 = match(me, y, ee, rr, task, scale)
    if not np.isfinite(d0[0]).all() or not np.isfinite(e0[0]).all():
        r.add(
            "candidate_information", "saturation", "inconclusive", "info", "Nonfinite pair loss on the selected scope."
        )
        return
    bl_d = float(d0[0].mean())
    bl_e = float(e0[0].mean())
    current_d = bl_d
    current_e = bl_e
    selected = []
    used = set()
    frontier = []
    trajectory = [_stage_row(0, [], selected, d0, e0, current_d, current_e, bl_d, bl_e)]
    stop = "group budget"
    last_d = d0
    last_e = e0
    # hard cap is on selected groups, not stages; pair-lookahead is bounded
    while len(selected) < budget.saturation_steps:
        choices = [n for n in accepted if n not in selected and not used.intersection(cg[n])]
        if not choices:
            stop = "no remaining disjoint groups"
            break
        combos = [(n,) for n in choices]
        if budget.saturation_steps - len(selected) >= 2:
            combos.extend((x, z) for x, z in itertools.combinations(choices, 2) if not set(cg[x]).intersection(cg[z]))
        best = None
        for combo in combos:
            trial = md.copy()
            for name in combo:
                trial += accepted[name][0]
            d = match(trial, y, dd, rr, task, scale, 1 + len(selected) + len(combo))
            gain = current_d - float(d[0].mean())
            row = {
                "stage": len(trajectory),
                "trial_groups": " + ".join(combo),
                "new_groups": len(combo),
                "discovery_gain": gain,
                "gain_per_group": gain / len(combo),
            }
            frontier.append(row)
            # choose largest per-group gain; input order deterministic on ties
            if np.isfinite(gain) and (best is None or row["gain_per_group"] > best[0]):
                best = (row["gain_per_group"], combo, d)
        if best is None or best[0] <= 1e-10:
            stop = "no positive discovery gain in screened singleton/pair frontier"
            break
        _, chosen, d = best
        # Freeze the discovery path before any held-out outcome is read. A
        # nonfinite evaluation is a reportability failure, not a new selection.
        for name in chosen:
            md += accepted[name][0]
            me += accepted[name][1]
            used.update(cg[name])
            selected.append(name)
        e = match(me, y, ee, rr, task, scale, 1 + len(selected))
        if not np.isfinite(e[0]).all():
            r.add(
                "candidate_information",
                "saturation",
                "inconclusive",
                "warning",
                "Discovery selected a path with nonfinite held-out contrasts; no replacement path chosen.",
                {"selected_groups": selected},
            )
            return
        trajectory.append(_stage_row(len(trajectory), chosen, selected, d, e, current_d, current_e, bl_d, bl_e))
        current_d = float(d[0].mean())
        current_e = float(e[0].mean())
        last_d = d
        last_e = e
    t = pd.DataFrame(trajectory)
    r.table("saturation_path", t)
    r.table("saturation_frontier", pd.DataFrame(frontier))
    r.table(
        "saturation_scope",
        pd.DataFrame(
            [
                {"partition": n, "row_position": int(p)}
                for n, arr in [("reference", rr), ("discovery", dd), ("evaluation", ee)]
                for p in arr
            ]
        ),
    )
    meta = {
        "eligible_groups": len(eligible),
        "screened_groups": len(accepted),
        "encoding_rejected": rejected,
        "selected_groups": selected,
        "reference_n": len(rr),
        "discovery_n": len(dd),
        "evaluation_n": len(ee),
        "stop_reason": stop,
        "heldout_cumulative_gain": float(bl_e - current_e),
        "candidate_block_weight": 1.0,
    }
    r.add(
        "candidate_information",
        "saturation",
        "descriptive" if len(trajectory) > 1 else "inconclusive",
        "review",
        f"{len(selected)} group(s) selected on discovery; held-out cumulative gain {bl_e - current_e:.4f}. Stop: {stop}.",
        meta,
        "saturation_path",
        "saturation_curve",
        "Full rematch within the same sampled reference pool, not the legacy 30-neighbor shortlist. Equal block "
        "mean-squared distances; singleton/pair lookahead, discovery gain per new block. Stopping is not proof of "
        "information saturation. No predictor is fitted.",
    )
    if not selected or len(trajectory) == 1:
        return
    # Sensitivity to a fixed predefined weight grid; never optimize on evaluation.
    rows = []
    for w in (0.5, 1.0, 2.0):
        d = match(base_d + w * (md - base_d), y, dd, rr, task, scale, 1 + w * len(selected))
        e = match(base_e + w * (me - base_e), y, ee, rr, task, scale, 1 + w * len(selected))
        rows.append(
            {
                "candidate_weight": w,
                "discovery_gain": bl_d - float(d[0].mean()),
                "evaluation_gain": bl_e - float(e[0].mean()),
            }
        )
    r.table("saturation_weight_sensitivity", pd.DataFrame(rows))
    r.add(
        "candidate_information",
        "saturation_weight_sensitivity",
        "descriptive",
        "info",
        "Fixed selected path under three declared relative block weights.",
        {},
        "saturation_weight_sensitivity",
        "saturation_weights",
        "Sensitivity only; no weight selected by held-out performance.",
    )
    # Context selected by the original discovery-only contrast structure.
    ct = r.tables.get("contrast_contexts")
    name = ct.iloc[0].context if ct is not None and len(ct) else None
    if name in df:
        s = df[name]
    elif name and time_col:
        s = (datetime_values(df[time_col], time_col).dt.hour // 6).astype("Int64")
    else:
        return
    codes, labels = discretize(s, a, np.r_[dd, ee])
    if codes is None:
        return
    # matched anchors, untied in both representations; distance support in both
    dk = ~(d0[2] | last_d[2]) & (d0[1] <= np.quantile(d0[1], 0.95)) & (last_d[1] <= np.quantile(last_d[1], 0.95))
    ek = ~(e0[2] | last_e[2]) & (e0[1] <= np.quantile(d0[1], 0.95)) & (last_e[1] <= np.quantile(last_d[1], 0.95))
    contexts = []
    for i, l in enumerate(labels):
        dg = dk & (codes[: len(dd)] == i)
        eg = ek & (codes[len(dd) :] == i)
        if dg.sum() < 20:
            continue
        row = {
            "context_bin": l,
            "discovery_n": int(dg.sum()),
            "evaluation_n": int(eg.sum()),
            "discovery_baseline_loss": float(d0[0][dg].mean()),
            "discovery_final_loss": float(last_d[0][dg].mean()),
            "evaluation_baseline_loss": float(e0[0][eg].mean()) if eg.sum() >= 20 else None,
            "evaluation_final_loss": float(last_e[0][eg].mean()) if eg.sum() >= 20 else None,
        }
        contexts.append(row)
    if contexts:
        r.table("saturation_context", pd.DataFrame(contexts))
        r.add(
            "candidate_information",
            "saturation_context",
            "descriptive",
            "review",
            f"Restoration before/after by discovery-selected context: {name}.",
            {"context": name, "min_bin_rows": 20},
            "saturation_context",
            "saturation_context",
            "Paired common-support untied anchors only. Context selected before this path; no causal interpretation.",
        )
