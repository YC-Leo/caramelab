"""Reproducible partition contracts."""

import numpy as np
import pandas as pd
from .schema import datetime_values


def choose_split(df, split, time_col, entity_col, budget):
    n = len(df)
    rng = np.random.default_rng(budget.seed)
    mode = split.mode
    if mode == "auto":
        if time_col and entity_col:
            raise ValueError("specify forward or group when both roles exist")
        mode = "forward" if time_col else "group" if entity_col else "iid"
    if mode not in ("iid", "group", "forward", "group_forward"):
        raise ValueError("split mode")
    if mode == "iid" and (time_col or entity_col):
        raise ValueError("iid split incompatible with declared dependence roles")
    t = datetime_values(df[time_col], time_col) if time_col else None
    if time_col and t.isna().any():
        raise ValueError("missing time role")
    if entity_col and df[entity_col].isna().any():
        raise ValueError("missing entity role")
    explicit = [split.reference, split.discovery, split.evaluation]
    if mode == "group_forward" and (not all((x is not None for x in explicit))):
        raise ValueError("group_forward requires explicit partitions")
    if split.embargo is not None and mode not in ("forward", "group_forward"):
        raise ValueError("embargo requires forward mode")
    if any((x is not None for x in explicit)):
        if any((x is None for x in explicit)):
            raise ValueError("provide all three split position arrays")
        groups = []
        for a in explicit:
            a = np.asarray(a)
            if (
                a.ndim != 1
                or a.dtype.kind not in "iu"
                or len(np.unique(a)) != len(a)
                or (a < 0).any()
                or (a >= n).any()
            ):
                raise ValueError("invalid split positions")
            groups.append(a.astype(int))
    elif mode == "group":
        if not entity_col:
            raise ValueError("group requires entity role")
        u = rng.permutation(df[entity_col].unique())
        g = np.split(u, [int(0.5 * len(u)), int(0.75 * len(u))])
        groups = [np.flatnonzero(df[entity_col].isin(i)) for i in g]
    elif mode == "forward":
        if not time_col:
            raise ValueError("forward requires time role")
        u = np.sort(t.unique())
        g = np.split(u, [int(0.5 * len(u)), int(0.75 * len(u))])
        groups = [np.flatnonzero(t.isin(i)) for i in g]
    else:
        groups = np.split(rng.permutation(n), [int(0.5 * n), int(0.75 * n)])
    if min(map(len, groups)) < 1 or len(np.unique(np.concatenate(groups))) != sum(map(len, groups)):
        raise ValueError("empty or overlapping split")
    if mode in ("group", "group_forward"):
        if not entity_col:
            raise ValueError("group requires entity role")
        ids = [set(df[entity_col].iloc[g]) for g in groups]
        if any((ids[i] & ids[j] for i, j in [(0, 1), (0, 2), (1, 2)])):
            raise ValueError("group leakage")
    if mode in ("forward", "group_forward"):
        if t is None or any((t.iloc[groups[i]].max() >= t.iloc[groups[i + 1]].min() for i in [0, 1])):
            raise ValueError("chronological leakage")
    if split.embargo is not None:
        gap = pd.Timedelta(split.embargo)
        if pd.isna(gap) or gap < pd.Timedelta(0):
            raise ValueError("invalid embargo")
        if any((t.iloc[groups[i + 1]].min() - t.iloc[groups[i]].max() < gap for i in [0, 1])):
            raise ValueError("split embargo violated")
    return (groups, mode)
