"""Temporal checks for forecasting-style data: label horizon, calendar support, serial dependence, entity history."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import datetime_values, finite, missing


def audit_temporal(r, df, target, time_col, origin, label_time, entity, groups):
    a, b, c = groups
    t = datetime_values(df[time_col], time_col)
    rows = []
    # Label horizon: how long after the decision origin the label becomes available.
    horizon = None
    if label_time:
        start = datetime_values(df[origin or time_col], origin or time_col)
        h = (datetime_values(df[label_time], label_time) - start).dt.total_seconds() / 3600
        horizon = {
            "median_hours": float(h.median()),
            "max_hours": float(h.max()),
            "negative_rows": int((h < 0).sum()),
        }
    # Calendar support: share of evaluation rows whose (month, weekday) cell appears in reference.
    cell = t.dt.month.astype(str) + "-" + t.dt.dayofweek.astype(str)
    seen = set(cell.iloc[a])
    calendar = float(cell.iloc[c].isin(seen).mean()) if len(c) else np.nan
    months = sorted(set(t.iloc[c].dt.month) - set(t.iloc[a].dt.month))
    # Serial dependence of the target: lag-1 autocorrelation within entity, in time order, reference rows only.
    ac = None
    if target is not None:
        y = finite(df[target])
        d = pd.DataFrame({"t": t.iloc[a].to_numpy(), "y": y[a], "e": df[entity].iloc[a].to_numpy() if entity else 0})
        d = d[np.isfinite(d.y)].sort_values(["e", "t"], kind="stable")
        d["lag"] = d.groupby("e").y.shift()
        d = d.dropna()
        if len(d) >= 30 and d.y.std() > 0 and d.lag.std() > 0:
            ac = float(np.corrcoef(d.y, d.lag)[0, 1])
    history = None
    if entity:
        first_eval = t.iloc[c].min()
        known = set(df[entity].iloc[a][t.iloc[a] < first_eval])
        history = float(df[entity].iloc[c].isin(known).mean())
    rows.append(
        {
            "evaluation_calendar_cells_seen_in_reference": calendar,
            "evaluation_months_absent_from_reference": ", ".join(map(str, months)) or "none",
            "target_lag1_autocorrelation_reference": ac,
            "evaluation_rows_with_entity_history": history,
            **({f"label_horizon_{k}": v for k, v in horizon.items()} if horizon else {}),
        }
    )
    table = pd.DataFrame(rows)
    r.table("temporal_checks", table)
    issues = []
    if calendar < 0.9:
        issues.append(f"{1 - calendar:.0%} of evaluation rows fall in calendar cells absent from reference")
    if ac is not None and abs(ac) > 0.5:
        issues.append(f"strong serial dependence (lag-1 autocorrelation {ac:.2f}): rows are not independent")
    if horizon and horizon["negative_rows"]:
        issues.append(f"{horizon['negative_rows']} rows have labels available before their origin")
    if not label_time:
        issues.append("label availability not declared, so the label horizon is unverified")
    r.add(
        "temporal",
        "forecast_contract",
        "descriptive",
        "review" if issues else "info",
        "; ".join(issues).capitalize() + "." if issues else "No temporal support issue recorded.",
        {
            "calendar_support": calendar,
            "lag1_autocorrelation": ac,
            "entity_history": history,
            "label_horizon": horizon,
            "issues": issues,
            "target_missing_rows": int(np.asarray(missing(df[target])).sum()) if target else None,
        },
        "temporal_checks",
        None,
        "Calendar support compares month-by-weekday cells; it does not prove seasonal patterns are learnable. Serial "
        "dependence means row counts overstate independent information. Future-dated features are checked through "
        "availability declarations, not inferred.",
    )
