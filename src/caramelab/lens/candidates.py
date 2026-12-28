"""Candidate restoration against a fixed target-blind visible shortlist."""

import numpy as np
import pandas as pd
from .geometry import encode
from .inference import null_donors, permutation_p, stable_seed
from .statistics import dcor, partial, gain

NULL_REPS = 49  # permutations of candidate values for the held-out gain null
REDUNDANT = 0.95  # |Spearman| with a visible feature at or above which a candidate re-weights, not restores
ORIGINS = ("external", "derived", "unknown")
KINDS = {
    "redundant": "re-weighting: the candidate nearly duplicates a visible feature (monotone screen)",
    "derived": "representation: the candidate is derived from visible features, so it adds no newly measured "
    "information; it can still make the geometry fit the target better",
    "external": "external measurement: a separately measured variable restores held-out agreement",
    "unknown": "origin unknown: the candidate may be a transformation of visible features (the redundancy screen "
    "only detects monotone copies)",
}


def _redundancy(Z, visible, ref, budget):
    """Largest |Spearman| between any candidate column and any visible (encoded) feature on reference rows."""
    if visible is None or not len(ref):
        return np.nan
    rows = ref[: max(30, min(len(ref), int(budget.max_bytes // max(8 * (Z.shape[1] + visible.shape[1]), 1))))]
    a = pd.DataFrame(Z[rows]).rank().to_numpy()
    b = pd.DataFrame(visible[rows]).rank().to_numpy()
    a, b = a - a.mean(0), b - b.mean(0)
    na, nb = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
    ok_a, ok_b = na > 0, nb > 0
    if not ok_a.any() or not ok_b.any():
        return np.nan
    c = (a[:, ok_a] / na[ok_a]).T @ (b[:, ok_b] / nb[ok_b])
    return float(np.abs(c).max())


def audit_candidates(
    r,
    candidate_features,
    cg,
    cav,
    require_availability,
    a,
    ref,
    dis,
    ev,
    budget,
    sample,
    batch,
    jd,
    dd,
    je,
    de,
    yd,
    ye,
    y,
    task,
    visible=None,
    design=None,
    origin=None,
):
    """Select using discovery only and report independent evaluation contrasts."""
    cr = []
    samp = sample(dis, min(700, max(30, int(np.sqrt(budget.max_bytes / 64)))))
    by_prov = {v["feature"]: v for v in cav}
    for n, v in cg.items():
        if any(
            (
                by_prov[f]["late"] or by_prov[f]["post_outcome"] or (require_availability and by_prov[f]["unknown"])
                for f in v
            )
        ):
            cr.append(
                {
                    "candidate": n,
                    "status": "unsupported",
                    "reason": "unsafe or required-but-unknown candidate provenance",
                }
            )
            continue
        Z, zvalid, zspec, ze = encode(candidate_features, list(v), a, budget)
        if ze or not zvalid[np.r_[ref, dis, ev]].all():
            cr.append(
                {
                    "candidate": n,
                    "status": "unsupported",
                    "reason": ze or "missing/unseen candidate values on matched audit scope",
                }
            )
            continue
        cb = max(1, min(batch, budget.max_bytes // max(24 * 30 * Z.shape[1], 1)))

        def dz(q, j, Z=Z, cb=cb):
            return np.concatenate(
                [
                    np.sqrt(np.mean((Z[q[i : i + cb, None], :] - Z[j[i : i + cb]]) ** 2, axis=-1))
                    for i in range(0, len(q), cb)
                ]
            )

        zd = dz(dis, jd[:, :30])
        zv = dz(ev, je[:, :30])
        gg, _ = gain(yd[:, :30], dd[:, :30], zd)
        gv, ratio = gain(ye[:, :30], de[:, :30], zv)
        redundancy = _redundancy(Z, visible, ref, budget)
        # Held-out null: candidate values moved between rows that are exchangeable under "no association" (the
        # inference design: rows, whole groups, within-group or serial shifts), only among the reference neighbours
        # and evaluation queries the statistic uses. Rows outside the audit never enter.
        rng = np.random.default_rng(stable_seed(budget.seed, "candidate-null-" + n))
        used = np.unique(je[:, :30])
        rows = np.r_[used, ev]
        parts = np.r_[np.zeros(len(used), int), np.full(len(ev), 2)]
        key = np.unique(Z[rows], axis=0, return_inverse=True)[1].ravel()
        donors, ninfo = null_donors(design, rows, parts, key, NULL_REPS, rng)
        if donors is None:
            test = {
                "p": None,
                "permutations": 0,
                "min_attainable_p": None,
                "monte_carlo_se": None,
                "null_q95": None,
                "beyond_null": None,
            }
        else:
            null = []
            for d in donors:
                Zp = Z.copy()
                Zp[rows] = Z[rows[d]]
                null.append(gain(ye[:, :30], de[:, :30], dz(ev, je[:, :30], Z=Zp))[0])
            test = permutation_p(gv, null)
        kind_origin = (origin or {}).get(n, "unknown")
        cr.append(
            {
                "candidate": n,
                "status": "descriptive",
                "marginal_dcor": dcor(Z[samp], y[samp], task),
                "marginal_sample_n": len(samp),
                "matched_contrast": partial(yd[:, :30], dd[:, :30], zd),
                "discovery_gain": gg,
                "heldout_gain": gv,
                "heldout_null_q95": test["null_q95"],
                "heldout_permutation_p": test["p"],
                "beyond_null": test["beyond_null"],
                "null_basis": ninfo["null_basis"],
                "null_exact_under": ninfo["exact_under"],
                "null_units": ninfo["units"],
                "permutations": test["permutations"],
                "min_attainable_p": test["min_attainable_p"],
                "monte_carlo_se": test["monte_carlo_se"],
                "origin": kind_origin,
                "visible_distance_ratio": ratio,
                "max_abs_spearman_with_visible": redundancy,
                "redundant_with_visible": bool(np.isfinite(redundancy) and redundancy >= REDUNDANT),
            }
        )
    ct = pd.DataFrame(cr)
    r.table("candidate_evidence", ct)
    good = ct[ct.status == "descriptive"]
    if len(good):
        winners = {
            col: str(good.loc[good[col].idxmax(), "candidate"])
            for col in ["marginal_dcor", "matched_contrast", "discovery_gain"]
        }
        selected = good[good.candidate == winners["matched_contrast"]].iloc[0]
        withheld = bool(pd.isna(selected.beyond_null))
        beats = bool(selected.beyond_null) if not withheld else False
        redundant = bool(selected.redundant_with_visible)
        kind = "redundant" if redundant else str(selected.origin)
        p = selected.heldout_permutation_p
        if withheld:
            text = (
                f"held-out gain {selected.heldout_gain:.4f} is descriptive only: no valid permutation null "
                f"({str(selected.null_basis).removeprefix('withheld: ')})."
            )
        elif beats:
            text = (
                f"held-out gain {selected.heldout_gain:.4f} is beyond its permutation null (p = {p:.3f}, "
                f"{int(selected.permutations)} permutations; {selected.null_basis}). Kind: {KINDS[kind]}."
            )
        else:
            text = (
                f"held-out gain {selected.heldout_gain:.4f} is not beyond its permutation null (p = {p:.3f}; "
                f"{selected.null_basis}). This test did not detect restoration; it is not evidence that the candidate "
                "carries no information."
            )
        status = "descriptive" if beats and kind in ("external", "unknown") else "inconclusive"
        r.add(
            "candidate_information",
            "restoration",
            status,
            "review" if status == "descriptive" else "info",
            f"Discovery matched-contrast selected {selected.candidate}; " + text,
            {
                "selection": winners,
                "heldout_gain": float(selected.heldout_gain),
                "heldout_null_q95": None if withheld else float(selected.heldout_null_q95),
                "heldout_permutation_p": None if withheld else float(p),
                "restores_beyond_null": None if withheld else beats,
                "inference_withheld": withheld,
                "null_basis": selected.null_basis,
                "null_exact_under": selected.null_exact_under,
                "permutations": int(selected.permutations),
                "min_attainable_p": None if withheld else float(selected.min_attainable_p),
                "monte_carlo_se": None if withheld else float(selected.monte_carlo_se),
                "restoration_kind": kind if beats else None,
                "origin": str(selected.origin),
                "redundant_with_visible": redundant,
                "visible_distance_ratio": float(selected.visible_distance_ratio),
            },
            "candidate_evidence",
            "candidate_bar",
            "Compare the discovery-selected group on held-out data, not a post-hoc optimum. The null moves candidate "
            "values only between rows the inference design treats as exchangeable (named in null_basis) and only "
            "among the rows the statistic uses; when no such design exists the gain is descriptive only. Beyond null "
            "means p <= 0.05 with ties counted against it; the 95th null percentile is description. Restoring "
            "agreement does not prove the candidate is the missing cause, and a derived candidate adds no newly "
            "measured information. Inspect candidate provenance and support; no automatic addition.",
        )
    else:
        r.add(
            "candidate_information",
            "restoration",
            "unsupported",
            "info",
            "All candidate groups lack common support.",
            {},
            "candidate_evidence",
        )
