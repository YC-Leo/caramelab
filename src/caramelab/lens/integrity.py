"""Schema and all-row integrity evidence, including observed/candidate provenance."""

import numpy as np
import pandas as pd
from .schema import numeric, finite, missing, datetime_values, check_availability
from .statistics import frac


def identifier_like(df, cols):
    """Columns that look like row labels rather than measurements; a review cue only, never removal.

    Rules (at least 30 non-missing values): every value distinct and either text/categorical or whole numbers; or a
    numeric column with at least 95% distinct values that is monotone with row order (|Spearman| >= 0.99).
    """
    rows = []
    for n in cols:
        s = df[n]
        keep = ~missing(s)
        if keep.sum() < 30:
            continue
        v = s[keep]
        distinct = v.nunique() / len(v)
        order = None
        reason = None
        if numeric(s):
            x = finite(s)[keep]
            if len(np.unique(x)) > 1:
                order = float(pd.Series(x).corr(pd.Series(np.flatnonzero(keep)), method="spearman"))
            if distinct == 1 and np.all(x == np.round(x)):
                reason = "distinct whole numbers"
            elif distinct >= 0.95 and order is not None and abs(order) >= 0.99:
                reason = "monotone with row order"
        elif distinct == 1:
            reason = "distinct labels"
        if reason:
            rows.append({"feature": n, "reason": reason, "distinct_fraction": distinct, "row_order_spearman": order})
    return pd.DataFrame(rows, columns=["feature", "reason", "distinct_fraction", "row_order_spearman"])


def audit_integrity(
    r,
    df,
    cols,
    target,
    time_col,
    entity,
    availability,
    origin_values,
    require_availability,
    candidate_features,
    ccols,
    candidate_availability,
):
    """Publish integrity findings and return gating evidence."""
    prof = []
    for n in cols:
        s = df[n]
        m = missing(s)
        u = s[~m].nunique()
        prof.append(
            {
                "feature": n,
                "type": "numeric" if numeric(s) else "categorical",
                "missing_or_nonfinite": int(m.sum()),
                "missing_rate": frac(m),
                "unique": int(u),
                "constant": u <= 1,
                "infinite": int(np.isinf(finite(s)).sum()) if numeric(s) else 0,
            }
        )
    p = pd.DataFrame(prof)
    r.table("feature_profile", p)
    dup = int(df[cols].duplicated().sum())
    conflict = 0
    if target:
        tdf = df.loc[~missing(df[target]), cols + [target]]
        if len(tdf) and dup:
            tdf = tdf[tdf[cols].duplicated(keep=False)]
            if len(tdf):
                conflict = int((tdf.groupby(cols, dropna=False, sort=False, observed=True)[target].nunique() > 1).sum())
    r.add(
        "integrity",
        "feature_integrity",
        "measured",
        "warning" if p.missing_or_nonfinite.sum() or conflict else "info",
        f"{int(p.missing_or_nonfinite.sum()):,} missing/nonfinite feature entries; "
        f"{dup:,} extra exact feature duplicates; {conflict:,} conflicting feature-vector "
        f"groups.",
        {
            "missing_entries": int(p.missing_or_nonfinite.sum()),
            "duplicates": dup,
            "conflicting_groups": conflict,
            "constant_features": int(p.constant.sum()),
            "target_missing": int(missing(df[target]).sum()) if target else None,
        },
        "feature_profile",
        "missing_bar",
        "Inspect missingness, recording granularity and duplicate provenance. Conflicts do not prove label errors.",
    )
    ids = identifier_like(df, cols)
    if len(ids):
        r.table("identifier_like", ids)
        r.add(
            "integrity",
            "identifier_like",
            "descriptive",
            "review",
            f"{len(ids):,} feature column(s) look like row identifiers: {', '.join(ids.feature[:5])}"
            + (" ..." if len(ids) > 5 else "")
            + ".",
            {"columns": len(ids), "features": ids.feature.tolist()},
            "identifier_like",
            None,
            "A column that only labels rows can look highly relevant when rows are stored in target order. If it is "
            "a label, declare it with roles={'metadata': [...]}; otherwise keep it and note why. These rules are "
            "heuristics: a genuine measurement can match them, and nothing is removed automatically.",
        )
    if time_col:
        t = datetime_values(df[time_col], time_col)
        d = t.to_frame("time")
        d["entity"] = df[entity].to_numpy() if entity else "all"
        gaps = []
        for _, v in d.groupby("entity", sort=False):
            z = v.time.sort_values()
            delta = z.diff().dropna().dt.total_seconds()
            gaps.extend(delta.tolist())
        pos = np.array(gaps)
        pos = pos[pos > 0]
        cad = float(np.median(pos)) if len(pos) else None
        r.add(
            "integrity",
            "time_integrity",
            "descriptive",
            "warning" if (np.array(gaps) == 0).any() else "info",
            "Time interval and repeated-timestamp review.",
            {
                "median_positive_interval_seconds": cad,
                "same_time_within_entity": int((np.array(gaps) == 0).sum()),
                "intervals_over_1_5_median": int((pos > 1.5 * cad).sum()) if cad else None,
            },
            None,
            None,
            "Irregular intervals are not missing observations unless cadence is known.",
        )
    av = check_availability(df, cols, availability, origin_values)
    r.table("availability", pd.DataFrame(av))
    unsafe = any((v["late"] or v["post_outcome"] for v in av))
    unknown = sum((v["unknown"] for v in av))
    r.add(
        "integrity",
        "availability",
        "measured" if availability else "unsupported",
        "critical" if unsafe else "warning" if require_availability and unknown else "info",
        f"Observed feature provenance: {sum((v['checked'] for v in av)):,} checked "
        f"entries; {sum((v['late'] for v in av)):,} late; {unknown:,} unknown.",
        {
            "features_checked": sum((v["checked"] > 0 for v in av)),
            "late_entries": sum((v["late"] for v in av)),
            "unknown_entries": unknown,
        },
        "availability",
        None,
        "Unknown provenance is not clearance; a high association cannot establish availability.",
    )
    cav = (
        check_availability(candidate_features, ccols, candidate_availability, origin_values)
        if candidate_features is not None
        else []
    )
    if cav:
        r.table("candidate_availability", pd.DataFrame(cav))
    topmiss = p[p.missing_rate > 0].sort_values("missing_rate", ascending=False).head(15).feature.tolist()
    if topmiss:
        mask = np.column_stack([missing(df[n]) for n in topmiss]).astype(np.int64)
        counts = mask.T @ mask / len(df)
        r.table(
            "co_missingness",
            pd.DataFrame(counts, columns=["missing:" + n for n in topmiss]).assign(feature=topmiss)[
                ["feature"] + ["missing:" + n for n in topmiss]
            ],
        )
        r.add(
            "integrity",
            "co_missingness",
            "descriptive",
            "review",
            "Joint missingness among up to 15 most incomplete features.",
            {"rows": len(df), "features": len(topmiss)},
            "co_missingness",
            "missing_heatmap",
            "Co-occurring missingness can indicate a shared feed or workflow problem, not necessarily missing at random.",
        )
    return (unsafe, unknown, cav)
