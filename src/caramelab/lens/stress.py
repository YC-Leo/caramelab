"""Opt-in synthetic independent-noise stress: geometry sensitivity, not feature inference."""

import numpy as np
import pandas as pd
from .saturation import block_distance, match, subsample
from .schema import missing, finite, cat


def audit_noise_stress(r, X, gr, df, target, task, budget):
    rng = np.random.default_rng(budget.seed + 504)
    if target:
        m = missing(df[target])
        gr = [p[~m[p]] for p in gr]
        y = finite(df[target]) if task == "regression" else cat(df[target]).to_numpy()
    else:
        y = np.zeros(len(df))
    ref = subsample(gr[0], min(budget.saturation_reference, 1200), rng)
    ev = subsample(gr[2], min(budget.saturation_queries, 600), rng)
    if min(len(ref), len(ev)) < 30 or len(ref) * len(ev) * 8 * 6 > budget.max_bytes // 2:
        r.add(
            "geometry",
            "noise_stress",
            "unsupported",
            "info",
            "Insufficient rows or work-array budget for noise stress.",
        )
        return
    if (len(ref) + len(ev)) * 256 * 8 * 3 > budget.max_bytes // 2:
        r.add("geometry", "noise_stress", "unsupported", "info", "Noise array budget exceeded.")
        return
    scale = float(np.std(y[ref])) if task == "regression" else 1.0
    if not np.isfinite(scale) or scale <= 1e-10:
        r.add("geometry", "noise_stress", "inconclusive", "info", "Collapsed target on stress reference subset.")
        return
    pos = np.r_[ref, ev]
    z = rng.normal(size=(len(pos), 256))
    z = (z - z[: len(ref)].mean(0)) / z[: len(ref)].std(0)
    base = block_distance(X, ev, ref) * X.shape[1]
    rows = []
    # cumulative coordinate-weighted distances mimic adding raw standardized dimensions
    original = match(base, y, ev, ref, task, scale, X.shape[1])
    for count in (0, 16, 64, 128, 256):
        if X.shape[1] + count > budget.max_encoded:
            continue
        d = base.copy()
        if count:
            d += block_distance(z[:, :count], np.arange(len(ref), len(pos)), np.arange(len(ref))) * count
        now = match(d, y, ev, ref, task, scale, X.shape[1] + count)
        good = ~(original[2] | now[2])
        recall = (
            float(np.mean([len(set(i) & set(j)) / 5 for i, j in zip(original[3][good], now[3][good])]))
            if good.sum() >= 20
            else None
        )
        rows.append(
            {
                "noise_dimensions": count,
                "total_dimensions": X.shape[1] + count,
                "neighbor_recall": recall,
                "untied_coverage": float(good.mean()),
                "target_pair_loss": float(now[0].mean()) if target and np.isfinite(now[0]).all() else None,
                "reference_n": len(ref),
                "evaluation_n": len(ev),
            }
        )
    if rows:
        r.table("noise_stress", pd.DataFrame(rows))
        r.add(
            "geometry",
            "noise_stress",
            "descriptive",
            "review",
            "Sensitivity to synthetic independent standardized noise dimensions.",
            {"reference_n": len(ref), "evaluation_n": len(ev), "seed": budget.seed + 504},
            "noise_stress",
            "noise_stress",
            "Fixed cumulative simulated noise, not a diagnosis of which real features are irrelevant. Recall "
            "excludes boundary ties. Target loss is a descriptive contrast, not prediction error.",
        )
    else:
        r.add("geometry", "noise_stress", "unsupported", "info", "Encoded dimension budget leaves no stress settings.")
