"""Sampling context and resampling yardsticks that respect how the partitions were formed.

A yardstick (bound) is only as good as the sampling model behind it. CarameLens therefore names the basis of every
bound and withholds it when the basis is not known:

- ``row_randomized``: CarameLens assigned rows to partitions at random. Permuting row membership reproduces that
  randomization exactly, whatever the dependence between rows.
- ``entity_randomized``: CarameLens assigned whole entities at random. Permuting entity membership is exact.
- ``source_randomized``: CarameLens assigned whole declared source groups at random. Permuting them is exact.
- ``entity_declared``: explicit partitions with a declared entity role. Entity permutation assumes entities are
  exchangeable between partitions (approximate).
- ``time_blocks``: time-ordered partitions. Contiguous blocks are permuted, approximate under stationarity and weak
  dependence between blocks.
- ``undeclared``: explicit partitions with no sampling unit declared. No bound is computed.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from math import comb

import numpy as np
import pandas as pd

from .schema import datetime_values

EXACT = {
    "row_randomized": True,
    "entity_randomized": True,
    "source_randomized": True,
    "entity_declared": False,
    "time_blocks": False,
}
DESCRIBE = {
    "row_randomized": "rows were assigned to partitions at random by CarameLens; membership permutation is exact",
    "entity_randomized": "entities were assigned to partitions at random by CarameLens; entity permutation is exact",
    "source_randomized": "whole source groups were assigned to partitions at random by CarameLens; source-group "
    "permutation is exact",
    "entity_declared": "explicit partitions with a declared entity role; assumes entities are exchangeable",
    "time_blocks": "time-ordered partitions; contiguous blocks are permuted, approximate under stationarity",
    "undeclared": "explicit partitions without a declared sampling unit; no sampling yardstick is computed",
}


def stable_seed(seed, *parts):
    """A seed that depends on names, not on column order."""
    return [int(seed)] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]


@dataclass(frozen=True)
class Sampling:
    basis: str
    units: np.ndarray | None  # one unit label per row of the frame (None when undeclared)
    dependence: str | None = None  # why rows cannot be resampled one by one despite a row-level assignment

    @property
    def exact(self):
        return EXACT.get(self.basis, False)

    @property
    def description(self):
        return DESCRIBE[self.basis]


def sampling_context(df, split, mode, entity, time_col, blocks):
    """Resolve the sampling basis from how the partitions were actually formed."""
    explicit = split.reference is not None
    if explicit:
        if entity:
            return Sampling("entity_declared", pd.factorize(df[entity])[0])
        if time_col:
            return Sampling("time_blocks", _time_blocks(df, time_col, blocks))
        return Sampling("undeclared", None)
    if mode == "iid":
        return Sampling("row_randomized", np.arange(len(df)))
    if mode == "group":
        return Sampling("entity_randomized", pd.factorize(df[entity])[0])
    return Sampling("time_blocks", _time_blocks(df, time_col, blocks))


def _time_blocks(df, time_col, blocks):
    """Equal-count contiguous blocks over the time order of all rows (ties kept together)."""
    t = datetime_values(df[time_col], time_col)
    rank = t.rank(method="min").to_numpy() - 1
    return np.minimum((rank * blocks // max(len(df), 1)).astype(int), blocks - 1)


def unit_layout(sampling, a, c):
    """Units of the pooled reference+evaluation rows, and how many reference units a permutation must keep."""
    pool = np.concatenate([a, c])
    if sampling.basis == "time_blocks":
        # Blocks are taken within each partition so that a block never straddles the partition boundary.
        u = np.concatenate([sampling.units[a] * 2, sampling.units[c] * 2 + 1])
    else:
        u = sampling.units[pool]
    labels, inv = np.unique(u, return_inverse=True)
    ref_units = np.unique(inv[: len(a)])
    if np.intersect1d(ref_units, np.unique(inv[len(a) :])).size:
        return pool, inv, None  # a unit appears on both sides: unit permutation is not defined
    return pool, inv, len(ref_units)


def membership_batches(inv, n_ref_units, n_units, reps, batch, rng):
    """Yield boolean reference-membership matrices for random unit permutations."""
    done = 0
    while done < reps:
        k = min(batch, reps - done)
        keys = rng.random((k, n_units))
        chosen = np.argsort(keys, axis=1)[:, :n_ref_units]
        member = np.zeros((k, n_units), bool)
        np.put_along_axis(member, chosen, True, axis=1)
        yield member[:, inv]
        done += k


def assignments(n_units, n_ref_units):
    return comb(n_units, n_ref_units)


# ----------------------------------------------------------------------------------------- per-feature statistics


class KS:
    """Two-sample Kolmogorov-Smirnov distance for one numeric feature under many memberships."""

    def __init__(self, values):
        order = np.argsort(values, kind="stable")
        self.order = order
        v = values[order]
        self.ends = np.r_[v[1:] != v[:-1], True]  # evaluate only at the end of each tie block

    def __call__(self, member):
        m = member[:, self.order]
        n1 = m.sum(1, keepdims=True)
        n2 = m.shape[1] - n1
        c1 = np.cumsum(m, 1, dtype=np.int64)
        c2 = np.arange(1, m.shape[1] + 1) - c1
        with np.errstate(invalid="ignore", divide="ignore"):
            d = np.abs(c1 / n1 - c2 / n2)[:, self.ends]
        return d.max(1)


class TV:
    """Total variation between category distributions for one categorical feature under many memberships."""

    def __init__(self, codes):
        self.codes = codes
        self.k = int(codes.max()) + 1 if len(codes) else 1

    def __call__(self, member):
        b = member.shape[0]
        off = (np.arange(b)[:, None] * self.k + self.codes[None, :]).ravel()
        tot = np.bincount(off, minlength=b * self.k).reshape(b, self.k)
        ref = np.bincount(off[member.ravel()], minlength=b * self.k).reshape(b, self.k)
        n1 = ref.sum(1, keepdims=True)
        n2 = tot.sum(1, keepdims=True) - n1
        with np.errstate(invalid="ignore", divide="ignore"):
            return 0.5 * np.abs(ref / n1 - (tot - ref) / n2).sum(1)


class Gap:
    """Evaluation minus reference missing rate for one feature under many memberships."""

    def __init__(self, miss):
        self.miss = miss.astype(float)

    def __call__(self, member):
        n1 = member.sum(1)
        n2 = member.shape[1] - n1
        r1 = member @ self.miss
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.abs((self.miss.sum() - r1) / n2 - r1 / n1)


def max_t_family(observed, perms, level):
    """Single-step maxT (Westfall-Young) on studentized statistics; the observed row is one of the B+1 rows.

    Each statistic is centred and scaled by its own permutation mean and standard deviation (observed row included,
    so the rows stay exchangeable under the null). The family threshold is taken from the distribution of the
    per-row maximum, so its resolution is 1/(B+1) whatever the number of statistics. Statistics with no permutation
    variation are left out (NaN). Returns adjusted p-values and per-statistic bounds such that
    observed > bound <=> adjusted p <= level.
    """
    S = np.vstack([observed[None, :], perms]).astype(float)  # (B+1, q)
    n = S.shape[0]
    mu = S.mean(0)
    sd = S.std(0)
    ok = sd > 1e-12 * np.maximum(1.0, np.abs(mu))
    adj = np.full(S.shape[1], np.nan)
    bound = np.full(S.shape[1], np.nan)
    if not ok.any():
        return adj, bound
    Z = (S[:, ok] - mu[ok]) / sd[ok]
    mx = np.sort(Z.max(1))  # ascending, one value per row (observed row included)
    adj[ok] = (n - np.searchsorted(mx, Z[0], side="left")) / n
    allowed = int(np.floor(level * n + 1e-9))  # flagged statistics need #{rows with max >= z} <= allowed
    if allowed < 1:
        bound[ok] = np.inf
    else:
        crit = mx[n - allowed - 1] if allowed < n else -np.inf  # z must exceed the (allowed+1)-th largest maximum
        bound[ok] = mu[ok] + sd[ok] * crit
    return adj, bound


def bootstrap_units(sampling, idx):
    """Resampling units for rows idx (rows themselves when units are rows)."""
    if sampling.basis == "row_randomized":
        return np.arange(len(idx))
    return pd.factorize(sampling.units[idx])[0]


# ------------------------------------------------------------------- permutation nulls for values attached to rows
# Candidate values and context labels were not randomized by CarameLens, so a null that moves them is valid only if the
# rows it moves them between are exchangeable under "no association". The Design says which rows are: it is built once
# from the roles and the split, and every such null draws from it. It is model-based inference (exchangeable units),
# unlike the stability bounds, which re-run the randomization CarameLens itself performed.
ALPHA = 0.05
MIN_NULL_ASSIGNMENTS = 1000


@dataclass(frozen=True)
class Design:
    unit: str | None  # "row", "entity", "source", or None (no unit; serial order is the dependence)
    units: np.ndarray | None  # unit code per row of the frame
    order: np.ndarray | None  # decision time (int64 ns) per row, or None
    withheld: str | None  # why no permutation null is valid, or None
    note: str
    inner: str | None = None  # a second unit nested within ``unit`` ("entity" or "source"), or None
    inner_units: np.ndarray | None = None
    input_note: str | None = None  # role problems seen only on rows outside the partitions (never used for inference)


def _codes(values):
    codes = pd.factorize(values, use_na_sentinel=True)[0]
    return np.where(codes < 0, -1, codes)


def _nesting(a, b):
    """'one_to_one', 'b_in_a' (each b code lies in one a code), 'a_in_b', or 'crossed' over paired codes."""
    pairs = pd.DataFrame({"a": a, "b": b}).drop_duplicates()
    b_in_a = not pairs.b.duplicated().any()
    a_in_b = not pairs.a.duplicated().any()
    if b_in_a and a_in_b:
        return "one_to_one"
    return "b_in_a" if b_in_a else "a_in_b" if a_in_b else "crossed"


def inference_design(df, entity, source_codes, decision, descriptive, rows=None, serial=None):
    """One description of row dependence for every permutation null of a row-attached value.

    ``rows`` are the assigned rows (reference, discovery, evaluation); unit nesting and missing IDs are judged on them
    only, so rows outside the partitions can never change the design. ``serial`` says a time or origin role is
    declared, even when the deployment does not order the partitions by it (descriptive).
    """
    n = len(df)
    rows = np.arange(n) if rows is None else np.unique(np.asarray(rows, int))
    serial = decision is not None if serial is None else bool(serial)
    ent = _codes(df[entity]) if entity else None
    src = None if source_codes is None else np.where(np.asarray(source_codes) < 0, -1, np.asarray(source_codes))
    roles = [name for name, on in (("entity", ent is not None), ("source", src is not None), ("time", serial)) if on]
    if descriptive:
        if roles:
            return Design(
                None,
                None,
                None,
                f"descriptive deployment: the declared {', '.join(roles)} role(s) make rows dependent, and the "
                "descriptive split ignores them, so rows cannot be treated as exchangeable",
                "withheld",
            )
        return Design("row", np.arange(n), None, None, "exchangeable rows (descriptive deployment)")
    input_note = None
    outside = np.setdiff1d(np.arange(n), rows)
    for name, codes in (("entity", ent), ("source", src)):
        if codes is None:
            continue
        gap = int((codes[rows] < 0).sum())
        if gap:
            return Design(
                None,
                None,
                None,
                f"{gap:,} of {len(rows):,} assigned rows have no {name} ID, so their dependence is unknown (to treat "
                f"each as its own {name}, fill the missing IDs with unique values before the audit)",
                "withheld",
            )
        if outside.size and (codes[outside] < 0).any():
            input_note = f"rows outside the partitions have missing {name} IDs; they do not enter any statistic"
    order = None
    if decision is not None:
        t = datetime_values(df[decision], decision)
        if getattr(t.dt, "tz", None) is not None:
            t = t.dt.tz_convert(None)
        order = t.to_numpy().astype("datetime64[ns]").astype(np.int64)
    if ent is not None and src is not None:
        nest = _nesting(ent[rows], src[rows])
        known = (ent >= 0) & (src >= 0)
        if outside.size and nest != "crossed" and _nesting(ent[known], src[known]) == "crossed":
            input_note = "entity and source cross only on rows outside the partitions; inference uses assigned rows"
        if nest == "one_to_one":
            return Design(
                "entity", ent, order, None, "entities (each source group is one entity)", input_note=input_note
            )
        if nest == "b_in_a":
            return Design(
                "entity", ent, order, None, "entities, with source groups nested within them", "source", src, input_note
            )
        if nest == "a_in_b":
            return Design(
                "source", src, order, None, "source groups, with entities nested within them", "entity", ent, input_note
            )
        return Design(
            None,
            None,
            order,
            "entity and source groups are crossed on the assigned rows: no single exchangeable unit",
            "withheld",
            input_note=input_note,
        )
    if src is not None:
        return Design(
            "source", src, order, None, "source groups (rows of one source are dependent)", input_note=input_note
        )
    if ent is not None:
        return Design("entity", ent, order, None, "entities (rows of one entity are dependent)", input_note=input_note)
    if order is not None:
        return Design(None, None, order, None, "one series in decision-time order (serial dependence)")
    return Design("row", np.arange(n), None, None, "exchangeable rows")


def _log10_factorial(m):
    from math import lgamma, log

    return lgamma(m + 1) / log(10)


def _log10_multinomial(values):
    """log10 of the number of distinct arrangements of ``values`` (repeated values are indistinguishable)."""
    counts = np.unique(np.asarray(values), return_counts=True)[1]
    return _log10_factorial(int(counts.sum())) - sum(_log10_factorial(int(c)) for c in counts)


def _cyclic_period(seq):
    """Smallest p such that rotating ``seq`` by p gives the same sequence (prefix function)."""
    m = len(seq)
    if m < 2:
        return 1
    pi = [0] * m
    for i in range(1, m):
        k = pi[i - 1]
        while k and seq[i] != seq[k]:
            k = pi[k - 1]
        if seq[i] == seq[k]:
            k += 1
        pi[i] = k
    p = m - pi[-1]
    return p if m % p == 0 else m


def _shift_bounds(m, serial):
    lo = max(1, m // 10) if serial else 1
    return lo, m - lo


def null_donors(design, rows, parts, key, reps, rng):
    """Donor positions (into ``rows``) for ``reps`` draws of a permutation null, or None with the reason.

    ``rows`` are the only frame rows the statistic uses (eligible, valid values); nothing outside them is ever drawn.
    ``parts`` gives each row's partition; values never move between partitions. ``key`` is an integer code of each row's
    value, used to see whether the value is constant within each unit and to count distinct value arrangements.

    The resolution floor applies to distinct value arrangements: permuting labelled rows whose values repeat yields
    fewer distinct nulls than labelled permutations, and a null with fewer than ``MIN_NULL_ASSIGNMENTS`` distinct
    arrangements is withheld. Both counts are returned.
    """
    rows, parts, key = np.asarray(rows), np.asarray(parts), np.asarray(key)
    info = {
        "null_basis": None,
        "exact_under": None,
        "units": None,
        "log10_distinct_assignments": None,
        "log10_labeled_permutations": None,
    }
    if design.withheld:
        info["null_basis"] = "withheld: " + design.withheld
        return None, info
    n = len(rows)
    floor = np.log10(MIN_NULL_ASSIGNMENTS)
    cells = []  # (index array into rows, kind): kind 'perm' or 'shift'
    serial = False
    if design.unit == "row":
        info.update(null_basis="rows permuted within each partition", exact_under="exchangeable rows", units=n)
        cells = [(np.flatnonzero(parts == p), "perm") for p in np.unique(parts)]
    elif design.unit is None:
        serial = True
        info.update(
            null_basis="circular shift in decision-time order within each partition",
            exact_under="approximate: stationary serial dependence",
            units=None,
        )
        for p in np.unique(parts):
            c = np.flatnonzero(parts == p)
            cells.append((c[np.argsort(design.order[rows[c]], kind="stable")], "shift"))
    else:
        u = pd.factorize(design.units[rows])[0]
        constant = pd.DataFrame({"u": u, "k": key}).groupby("u").k.nunique().le(1).all()
        n_units = int(u.max()) + 1 if n else 0
        info["units"] = n_units
        if constant:
            info.update(
                null_basis=f"whole {design.unit} groups swapped (the value is constant within each group)",
                exact_under=f"exchangeable {design.unit} groups",
            )
            first = np.zeros(n_units, int)
            seen = np.zeros(n_units, bool)
            for i, g in enumerate(u):
                if not seen[g]:
                    first[g], seen[g] = i, True
            sig = pd.DataFrame({"u": u, "p": parts}).groupby("u").p.apply(lambda s: tuple(sorted(set(s))))
            classes = [np.asarray(ix) for ix in sig.groupby(sig).groups.values()]
            log_labeled = sum(_log10_factorial(len(c)) for c in classes)
            log_ways = sum(_log10_multinomial(key[first[c]]) for c in classes)
            info.update(log10_distinct_assignments=float(log_ways), log10_labeled_permutations=float(log_labeled))
            if log_ways < floor:
                info["null_basis"] = (
                    f"withheld: too few {design.unit} groups ({n_units}): their values allow only "
                    f"10^{log_ways:.2f} distinct arrangements (fewer than {MIN_NULL_ASSIGNMENTS:,})"
                )
                return None, info
            donors = []
            for _ in range(reps):
                to = np.arange(n_units)
                for c in classes:
                    to[c] = c[rng.permutation(len(c))]
                donors.append(first[to[u]])
            return donors, info
        unit, strata = design.unit, u
        if design.inner is not None:
            iu = pd.factorize(design.inner_units[rows])[0]
            if pd.DataFrame({"u": iu, "k": key}).groupby("u").k.nunique().le(1).all():
                info["null_basis"] = (
                    f"withheld: the value varies within {design.unit} groups but is constant within the nested "
                    f"{design.inner} groups; nested-group permutations are not drawn in this version"
                )
                return None, info
            unit, strata = design.inner, iu
            info["units"] = int(iu.max()) + 1 if n else 0
        kind = "shift" if design.order is not None else "perm"
        nested = f" (nested in {design.unit} groups)" if unit != design.unit else ""
        info.update(
            null_basis=(
                f"values {'circularly shifted in decision-time order' if kind == 'shift' else 'permuted'} within each "
                f"{unit} group{nested} and partition (tests information beyond {unit} membership)"
            ),
            exact_under=(
                f"approximate: stationary dependence within {unit} groups"
                if kind == "shift"
                else f"rows exchangeable within {unit} groups"
            ),
        )
        frame = pd.DataFrame({"u": strata, "p": parts, "i": np.arange(n)})
        for _, g in frame.groupby(["u", "p"]).i:
            c = g.to_numpy()
            if kind == "shift":
                c = c[np.argsort(design.order[rows[c]], kind="stable")]
            cells.append((c, kind))
    log_labeled = log_ways = 0.0
    for c, kind in cells:
        m = len(c)
        if m < 2:
            continue
        if kind == "perm":
            log_labeled += _log10_factorial(m)
            log_ways += _log10_multinomial(key[c])
        else:
            lo, hi = _shift_bounds(m, serial)
            shifts = max(hi - lo + 1, 1) if hi >= lo else 1
            log_labeled += np.log10(shifts)
            log_ways += np.log10(min(shifts, _cyclic_period(key[c].tolist())))  # rotations repeat with the period
    info.update(log10_distinct_assignments=float(log_ways), log10_labeled_permutations=float(log_labeled))
    if log_ways < floor:
        info["null_basis"] = (
            f"withheld: only 10^{log_ways:.2f} distinct null arrangements of the values (fewer than "
            f"{MIN_NULL_ASSIGNMENTS:,})"
        )
        return None, info
    donors = []
    for _ in range(reps):
        d = np.arange(n)
        for c, kind in cells:
            m = len(c)
            if m < 2:
                continue
            if kind == "perm":
                d[c] = c[rng.permutation(m)]
            else:
                lo, hi = _shift_bounds(m, serial)
                s = int(rng.integers(lo, hi + 1)) if hi >= lo else 1
                d[c] = np.roll(c, s)
        donors.append(d)
    return donors, info


def permutation_p(observed, null):
    """Rank-based p with ties counted against the claim, its resolution and Monte Carlo error."""
    null = np.asarray(null, float)
    reps = len(null)
    exceed = int(np.sum(~(null < observed)))  # NaN draws count as exceeding (conservative)
    p = (1 + exceed) / (reps + 1)
    return {
        "p": float(p),
        "permutations": reps,
        "min_attainable_p": float(1 / (reps + 1)),
        "monte_carlo_se": float(np.sqrt(p * (1 - p) / reps)) if reps else None,
        "null_q95": float(np.nanquantile(null, 0.95)) if np.isfinite(null).any() else None,
        "beyond_null": bool(np.isfinite(observed) and observed > 0 and p <= ALPHA),
    }
