"""Descriptive missingness patterns; no missing-data mechanism is inferred."""

import numpy as np
import pandas as pd
from .schema import missing, finite, cat
from .statistics import eta, safe_corr


def missingness_target_table(df, cols, target, task, reference, evaluation):
    """Missing-indicator associations on separate partitions, no imputation."""
    y = finite(df[target]) if task == "regression" else cat(df[target]).to_numpy()
    observed = ~missing(df[target])
    rows = []
    for col in cols:
        mask = missing(df[col])
        row = {"feature": col, "metric": "abs_Spearman" if task == "regression" else "eta_squared_missing_by_class"}
        for part, positions in [("reference", reference), ("evaluation", evaluation)]:
            ix = positions[observed[positions]]
            m = mask[ix]
            n = int(m.sum())
            value = None
            if min(n, len(ix) - n) >= 30:
                value = safe_corr(m.astype(float), y[ix]) if task == "regression" else eta(m.astype(float), y[ix])
                if value is not None:
                    value = abs(value)
            row.update({part + "_effect": value, part + "_missing": n, part + "_observed": len(ix) - n})
        rows.append(row)
    return pd.DataFrame(rows)


def missing_jaccard(df, cols):
    """Pairwise overlap normalized by union; undefined if neither is missing."""
    mask = np.column_stack([missing(df[col]) for col in cols]).astype(np.int64)
    joint = mask.T @ mask
    counts = mask.sum(0)
    union = counts[:, None] + counts[None, :] - joint
    values = np.divide(joint, union, out=np.full(joint.shape, np.nan), where=union > 0)
    return pd.DataFrame(values, columns=["missing:" + c for c in cols]).assign(feature=cols)[
        ["feature"] + ["missing:" + c for c in cols]
    ]


def audit_missingness(r, df, cols, target, task, reference, evaluation):
    top = (
        r.tables["feature_profile"]
        .query("missing_rate > 0")
        .sort_values("missing_rate", ascending=False)
        .head(15)
        .feature.tolist()
    )
    if top:
        table = missing_jaccard(df, top)
        r.table("missingness_jaccard", table)
        r.add(
            "integrity",
            "missingness_overlap",
            "descriptive",
            "review",
            "Overlap of missing-row sets (Jaccard), for the 15 most incomplete features.",
            {"features": len(top)},
            "missingness_jaccard",
            "missing_jaccard",
            "Shared missing rows suggest a common dependency; cannot establish the cause.",
        )
    if target is not None and top:
        tab = missingness_target_table(df, cols, target, task, reference, evaluation)
        r.table("missingness_target", tab)
        count = int(tab.reference_effect.notna().sum())
        r.add(
            "integrity",
            "missingness_target_association",
            "descriptive" if count else "inconclusive",
            "review",
            f"{count} missing indicators have sufficient reference support for a marginal target association.",
            {"eligible_reference_features": count, "minimum_per_missing_state": 30},
            "missingness_target",
            "missing_target",
            "Target-associated missingness can suggest systematic availability or selection effects. It does not "
            "identify MCAR, MAR or MNAR; evaluation effects are descriptive confirmation, not a significance test.",
        )
