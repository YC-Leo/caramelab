"""Deployment intent: which question the partitions answer, and the evidence that they answer it.

A split is only meaningful for the deployment it imitates. CarameLens never infers temporal validity from an absent
role, and never silently treats time-stamped data as exchangeable rows.

Supported regimes for row-level tasks:

=====================  ==========================================  ===========================================
deployment             partitions                                  question
=====================  ==========================================  ===========================================
exchangeable           rows assigned at random                     new rows like the existing ones
future                 forward in time (time, or origin, role)     later decisions, same population
new_entity             whole entities assigned at random           entities never seen before (cold start)
known_entity_future    forward in time, entities on both sides     the same entities, later in time
new_entity_future      explicit partitions, disjoint entities      new entities, later in time
descriptive            rows at random, roles ignored for the split description only; no deployment validity
=====================  ==========================================  ===========================================

Interaction regimes (user/item) are handled by the interaction adapter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Split
from .schema import datetime_values

ROW_DEPLOYMENTS = ("exchangeable", "future", "new_entity", "known_entity_future", "new_entity_future", "descriptive")


def resolve(deployment, split, time_col, origin, entity):
    """Return (split, ordering column, entity for the split, deployment name, declared?).

    The ordering column is the decision time: the ``origin`` role when declared, otherwise the ``time`` role. When both
    are declared, the observation time is never used as the decision time.
    """
    order = origin or time_col
    explicit = split.reference is not None
    if deployment is not None and deployment not in ROW_DEPLOYMENTS:
        raise ValueError(f"deployment must be one of {', '.join(ROW_DEPLOYMENTS)}")
    if deployment is None:
        if explicit:
            return split, order, entity, None, False
        if split.mode != "auto":
            name = {"iid": "exchangeable", "forward": "future", "group": "new_entity"}.get(split.mode)
            if split.mode == "forward" and entity:
                name = "known_entity_future"
            return split, order, entity, name, False
        if origin and not time_col:
            raise ValueError(
                "an origin role implies a temporal deployment: pass deployment='future' (forward partitions ordered "
                "by origin) or deployment='descriptive' (rows at random, no deployment validity)"
            )
        if time_col and entity:
            raise ValueError(
                "time and entity roles: pass deployment='known_entity_future', 'new_entity', "
                "'new_entity_future' (explicit partitions) or 'descriptive'"
            )
        if time_col:
            return Split("forward", embargo=split.embargo), order, None, "future", False
        if entity:
            return Split("group"), order, entity, "new_entity", False
        return Split("iid"), None, None, "exchangeable", False
    if deployment == "descriptive":
        return Split("iid"), None, None, deployment, True
    if deployment == "exchangeable":
        if order or entity:
            raise ValueError("exchangeable deployment conflicts with time/origin/entity roles; use 'descriptive'")
        return (split if explicit else Split("iid")), None, None, deployment, True
    if deployment == "future":
        if not order:
            raise ValueError("future deployment requires a time or origin role")
        return (split if explicit else Split("forward", embargo=split.embargo)), order, None, deployment, True
    if deployment == "new_entity":
        if not entity:
            raise ValueError("new_entity deployment requires an entity role")
        return (split if explicit else Split("group")), order, entity, deployment, True
    if deployment == "known_entity_future":
        if not (entity and order):
            raise ValueError("known_entity_future requires entity and time (or origin) roles")
        return (split if explicit else Split("forward", embargo=split.embargo)), order, None, deployment, True
    if not explicit:
        raise ValueError("new_entity_future requires explicit reference/discovery/evaluation positions")
    return (
        Split("group_forward", split.reference, split.discovery, split.evaluation, split.embargo),
        order,
        entity,
        deployment,
        True,
    )


def nanoseconds(s):
    """UTC timestamps as datetime64[ns] (NaT kept)."""
    return s.dt.tz_convert(None).to_numpy().astype("datetime64[ns]")


def label_key(df, order, target_available):
    """Earliest decision time at which each row's label is usable (int64 ns; unknown -> never).

    A label is usable at decision time ``t`` when ``key <= t``: the later of its declared availability and the row's
    own decision time plus one nanosecond (a label is never usable at or before its own decision). Missing
    availability stays unknown and is never treated as available. Same as-of rule as feature ``available_at``.
    """
    never = np.iinfo(np.int64).max
    if order is None:
        return None
    t = nanoseconds(datetime_values(df[order], order)).astype(np.int64)
    key = t + 1
    if target_available:
        a = nanoseconds(datetime_values(df[target_available], target_available, errors="coerce"))
        unknown = np.isnat(a)
        key = np.where(unknown, never, np.maximum(a.astype(np.int64), key))
    return key


def contract(df, cols, groups, mode, order, entity, target_available, deployment, declared, max_bytes, source=None):
    """Purge labels unusable at each stage boundary and record what the partitions verify.

    Reference labels must be usable when the first discovery decision is made; reference and discovery labels when
    the first evaluation decision is made. Returns (groups, table, metrics).
    """
    groups = [np.asarray(g) for g in groups]
    notes = []
    purged = [0, 0]
    unknown_rows = 0
    t = datetime_values(df[order], order) if order else None
    if target_available and t is not None and mode in ("forward", "group_forward"):
        key = label_key(df, order, target_available)
        never = np.iinfo(np.int64).max
        tn = nanoseconds(t).astype(np.int64)
        bounds = (tn[groups[1]].min(), tn[groups[2]].min())  # discovery start, evaluation start
        for i in (0, 1):
            late = key[groups[i]] > bounds[i]
            unknown_rows += int((key[groups[i]] == never).sum())
            purged[i] = int(late.sum())
            groups[i] = groups[i][~late]
        notes.append(
            "reference labels not usable at the discovery start, and discovery labels not usable at the evaluation "
            "start, were purged; unknown availability counts as not usable"
        )
    elif target_available and mode not in ("forward", "group_forward"):
        notes.append("label availability declared but the partitions are not time-ordered: not applied")
    elif mode in ("forward", "group_forward"):
        notes.append("label availability not declared: the label horizon is unverified")
    if min(map(len, groups)) < 1:
        raise ValueError("purging label-availability overlap left an empty partition")
    rows = []
    for name, g in zip(("reference", "discovery", "evaluation"), groups):
        row = {"partition": name, "rows": len(g)}
        if t is not None:
            row["first_time"] = str(t.iloc[g].min())
            row["last_time"] = str(t.iloc[g].max())
        if entity:
            row["entities"] = int(df[entity].iloc[g].nunique())
            row["rows_missing_entity_id"] = int(df[entity].iloc[g].isna().sum())
        if source:
            row["source_groups"] = int(df[source].iloc[g].nunique())
            row["rows_missing_source_id"] = int(df[source].iloc[g].isna().sum())
        rows.append(row)
    table = pd.DataFrame(rows)
    # Exact feature-vector duplicates that cross partitions (hash per row; bounded O(rows) memory).
    cross = None
    if cols and len(df) * 16 <= max_bytes:
        h = pd.util.hash_pandas_object(df[cols], index=False).to_numpy()
        cross = int(np.isin(h[groups[2]], h[groups[0]]).sum())
    chronology = None
    if t is not None and mode in ("forward", "group_forward"):
        chronology = bool(t.iloc[groups[0]].max() < t.iloc[groups[2]].min())
    separated = None
    if entity and mode in ("group", "group_forward"):
        ids = [set(df[entity].iloc[g]) for g in groups]
        separated = not (ids[0] & ids[2] or ids[1] & ids[2] or ids[0] & ids[1])
    shared = None
    if entity and mode not in ("group", "group_forward"):
        shared = float(df[entity].iloc[groups[2]].isin(set(df[entity].iloc[groups[0]])).mean())
    source_cross = None
    if source:
        ref_sources = set(df[source].iloc[groups[0]].dropna())
        source_cross = int(df[source].iloc[groups[2]].isin(ref_sources).sum())
        if source_cross:
            notes.append(
                "evaluation rows share a declared source group with reference rows: those reference rows are excluded "
                "from their neighbour pools"
            )
    missing_ids = {}
    for name, col in (("entity", entity), ("source", source)):
        if col:
            counts = [int(df[col].iloc[g].isna().sum()) for g in groups]
            missing_ids[name] = dict(zip(("reference", "discovery", "evaluation"), counts))
            if sum(counts):
                notes.append(
                    f"{sum(counts):,} assigned rows have no {name} ID (reference {counts[0]:,}, discovery "
                    f"{counts[1]:,}, evaluation {counts[2]:,}). A missing ID is not evidence of an independent "
                    f"{name}: such rows are kept in the descriptive statistics, any random split places each one on its "
                    f"own, and permutation inference that depends on {name} groups is withheld. Fill the IDs with "
                    "unique values to declare each row its own group."
                )
    metrics = {
        "deployment": deployment or "not declared",
        "deployment_declared": declared,
        "split_mode": mode,
        "ordering_column": order,
        "label_available_column": target_available,
        "purged_reference_rows": purged[0],
        "purged_discovery_rows": purged[1],
        "unknown_label_availability_rows": unknown_rows,
        "chronology_verified": chronology,
        "entities_disjoint": separated,
        "evaluation_rows_with_known_entity": shared,
        "evaluation_rows_duplicating_reference": cross,
        "evaluation_rows_sharing_reference_source": source_cross,
        "rows_missing_role_ids": missing_ids or None,
        "notes": notes,
    }
    return groups, table, metrics
