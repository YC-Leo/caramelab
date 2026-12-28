"""User-item interaction data: coverage, sparsity, popularity, feedback decomposition and cold-start regimes.

Crossed keys (every row has a user and an item) have no single independent sampling unit, so this module gives
descriptive summaries only: no p-values or intervals are claimed for crossed dependence. Observed feedback is not a
random sample of preferences: a missing interaction is not a negative, and exposure is unknown.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .inference import stable_seed
from .schema import datetime_values, finite, numeric


def _gini(x):
    x = np.sort(np.asarray(x, float))
    i = np.arange(1, len(x) + 1)
    return float((2 * i - len(x) - 1).dot(x) / (len(x) * x.sum())) if len(x) and x.sum() else np.nan


def _q(s):
    return {k: float(v) for k, v in zip(("min", "median", "q90", "max"), np.quantile(s, [0, 0.5, 0.9, 1]))}


def _share(values, key):
    """Between-key share of feedback variance (descriptive, one key at a time)."""
    d = pd.DataFrame({"v": values, "k": key})
    tot = ((d.v - d.v.mean()) ** 2).sum()
    m = d.groupby("k").v.agg(["mean", "size"])
    return float((m["size"] * (m["mean"] - d.v.mean()) ** 2).sum() / tot) if tot > 0 else np.nan


def _concentration(counts, key, points=101):
    """Share of interactions taken by the most active fraction of keys (a cumulative concentration curve)."""
    c = np.sort(np.asarray(counts, float))[::-1]
    f = np.linspace(0, 1, points)
    cum = np.concatenate([[0.0], np.cumsum(c) / c.sum()])
    return pd.DataFrame(
        {"key": key, "key_fraction": f, "interaction_share": np.interp(f * len(c), np.arange(len(c) + 1), cum)}
    )


def audit_interactions(r, df, user, item, target, time_col, budget):
    u0, i0 = df[user].astype("string"), df[item].astype("string")
    keyed = (u0.notna() & i0.notna()).to_numpy()
    missing_keys = int((~keyed).sum())
    df = df[keyed]
    u, i = u0[keyed], i0[keyed]
    n, nu, ni = len(df), u.nunique(), i.nunique()
    per_user, per_item = u.value_counts(), i.value_counts()
    per_pair = pd.Series(1, index=pd.MultiIndex.from_arrays([u, i])).groupby(level=[0, 1]).size()
    pairs = len(per_pair)
    top = per_item.sort_values(ascending=False)
    head = max(1, int(np.ceil(0.01 * ni)))
    summary = {
        "interactions": n,
        "rows_missing_user_or_item": missing_keys,
        "users": int(nu),
        "items": int(ni),
        "distinct_user_item_pairs": pairs,
        # Occupancy of the user x item matrix: distinct observed pairs over possible pairs (0 to 1). Repeated events
        # on the same pair are intensity, reported separately, never density.
        "density": pairs / (nu * ni) if nu and ni else np.nan,
        "repeated_user_item_pairs": int(n - pairs),
        "pairs_with_repeats": int((per_pair > 1).sum()),
        "events_per_pair_mean": float(n / pairs) if pairs else np.nan,
        "events_per_pair_max": int(per_pair.max()) if pairs else 0,
        "item_popularity_gini": _gini(per_item.to_numpy()),
        "top_1pct_items_share": float(top.iloc[:head].sum() / n) if n else np.nan,
        "users_with_one_interaction": int((per_user == 1).sum()),
        "items_with_one_interaction": int((per_item == 1).sum()),
        **{f"interactions_per_user_{k}": v for k, v in _q(per_user.to_numpy()).items()},
        **{f"interactions_per_item_{k}": v for k, v in _q(per_item.to_numpy()).items()},
    }
    feedback = None
    if target is not None and numeric(df[target]):
        y = finite(df[target])
        ok = np.isfinite(y)
        feedback = {
            "feedback_mean": float(y[ok].mean()),
            "feedback_distinct_values": int(pd.Series(y[ok]).nunique()),
            "between_user_share": _share(y[ok], u[ok].to_numpy()),
            "between_item_share": _share(y[ok], i[ok].to_numpy()),
        }
        summary.update(feedback)
    r.table("interaction_summary", pd.DataFrame([summary]))
    r.table(
        "interaction_concentration",
        pd.concat([_concentration(per_user, "user"), _concentration(per_item, "item")], ignore_index=True),
    )
    r.add(
        "interactions",
        "coverage",
        "measured",
        "review" if summary["density"] < 0.01 or summary["top_1pct_items_share"] > 0.2 else "info",
        f"{n:,} interactions between {nu:,} users and {ni:,} items on {pairs:,} distinct pairs (density "
        f"{summary['density']:.2%} of possible pairs; {summary['events_per_pair_mean']:.1f} events per pair); the top "
        f"1% of items take {summary['top_1pct_items_share']:.0%} of interactions."
        + (f" {missing_keys:,} rows without a user or item key were excluded." if missing_keys else ""),
        summary,
        "interaction_concentration",
        "interaction_count_plot",
        "Density is the share of possible user-item pairs observed at least once; repeated events on one pair are "
        "reported as intensity. Crossed user/item keys have no single independent unit, so these are descriptive summaries without "
        "intervals. A missing interaction is not a negative and exposure is unknown, so popularity mixes preference "
        "with exposure. Between-user and between-item shares are computed one key at a time, not as a crossed "
        "variance decomposition.",
    )
    # Cold-start regimes. With a time role: forward split at the 75th percentile of time. Without one, each regime
    # is imitated by holding out a random quarter of users, of items, or of both.
    rng = np.random.default_rng(stable_seed(budget.seed, "interactions"))
    rows = []
    repeat_share = None
    if time_col:
        t = datetime_values(df[time_col], time_col)
        cut = t.quantile(0.75)
        train, test = (t < cut).to_numpy(), (t >= cut).to_numpy()
        ku, ki = set(u[train]), set(i[train])
        uu, ii = u[test].isin(ku).to_numpy(), i[test].isin(ki).to_numpy()
        for name, mask in [
            ("known user, known item", uu & ii),
            ("new user, known item", ~uu & ii),
            ("known user, new item", uu & ~ii),
            ("new user, new item", ~uu & ~ii),
        ]:
            rows.append({"regime": name, "split": "forward in time", "share_of_later_interactions": float(mask.mean())})
        seen_pairs = set(zip(u[train], i[train]))
        repeat_share = float(np.mean([p in seen_pairs for p in zip(u[test], i[test])])) if test.any() else None
    users, items = u.unique(), i.unique()
    hold_u = set(rng.choice(users, max(1, len(users) // 4), replace=False))
    hold_i = set(rng.choice(items, max(1, len(items) // 4), replace=False))
    for name, mask in [
        ("user-disjoint (new users)", u.isin(hold_u)),
        ("item-disjoint (new items)", i.isin(hold_i)),
        ("crossed cold start (new user and new item)", u.isin(hold_u) & i.isin(hold_i)),
    ]:
        test = mask.to_numpy()
        train_rows = ~(u.isin(hold_u) | i.isin(hold_i)).to_numpy()
        rows.append(
            {
                "regime": name,
                "split": "random quarter of keys held out",
                "held_out_interactions": int(test.sum()),
                "held_out_users_with_any_training_row": float(
                    pd.Series(u[test].unique()).isin(set(u[train_rows])).mean()
                )
                if test.any()
                else np.nan,
            }
        )
    regimes = pd.DataFrame(rows)
    r.table("cold_start_regimes", regimes)
    fwd = regimes[regimes.split == "forward in time"] if "split" in regimes else regimes.iloc[:0]
    new_share = (
        float(fwd.loc[fwd.regime.ne("known user, known item"), "share_of_later_interactions"].sum())
        if len(fwd)
        else None
    )
    r.add(
        "interactions",
        "cold_start",
        "descriptive",
        "review" if new_share is not None and new_share >= 0.25 else "info",
        "Cold-start regimes tabulated; each split answers one deployment question only."
        + (
            f" Forward in time, {new_share:.0%} of later interactions involve a new user or item."
            if new_share is not None
            else ""
        ),
        {
            "regimes": regimes.regime.tolist(),
            "time_ordered": bool(time_col),
            "later_share_new_user_or_item": new_share,
            "later_share_repeating_a_seen_pair": repeat_share,
        },
        "cold_start_regimes",
        None,
        "Known-user/item, new-user, new-item and crossed cold start are different deployments; a split that "
        "imitates one says nothing about the others. No ranking model is fitted or compared.",
    )
