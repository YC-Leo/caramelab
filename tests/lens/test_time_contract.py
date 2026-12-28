"""One time contract: decision time, label availability per stage, and as-of entity-scope pools."""

import numpy as np
import pandas as pd
import pytest

from caramelab import lens
from caramelab.lens import Split

OFF = dict(sensitivity=None, representation=None)


def _entity_panel(seed=42, entities=48, rows=40):
    g = np.random.default_rng(seed)
    e = np.repeat(np.arange(entities), rows)
    day = pd.Timestamp("2022-01-01") + pd.to_timedelta(np.tile(np.arange(rows), entities), unit="D")
    d = pd.DataFrame({"e": e, "when": day, "x": g.normal(size=len(e))})
    d["y"] = d.x + 0.1 * g.normal(size=len(e))
    return d


def _scope(d, roles, **kw):
    return lens.audit(
        d,
        target="y",
        task="regression",
        roles=roles,
        deployment="known_entity_future",
        modules=["entity_scope"],
        **OFF,
        **kw,
    )


def _finding(r, engine, code):
    return next(f for f in r.findings if f.engine == engine and f.code == code)


def test_origin_and_time_roles_give_identical_as_of_pools():
    d = _entity_panel()
    a = _scope(d, {"entity": "e", "origin": "when"})
    b = _scope(d, {"entity": "e", "time": "when"})
    pd.testing.assert_frame_equal(a.tables["entity_cross_queries"], b.tables["entity_cross_queries"])
    fa = _finding(a, "entity_scope", "shared_structure").metrics
    assert fa["time_order_respected"] is True
    assert fa["as_of_pairs_checked"] > 0 and fa["as_of_pairs_violating"] == 0


def test_chronology_claim_comes_from_the_pairs_actually_used():
    d = _entity_panel()
    r = lens.audit(
        d.drop(columns="when"),
        target="y",
        task="regression",
        roles={"entity": "e"},
        deployment="new_entity",
        modules=["entity_scope"],
        **OFF,
    )
    m = _finding(r, "entity_scope", "shared_structure").metrics
    assert m["time_order_respected"] is None  # negative control: no time role, no chronology claim


def test_decision_origin_orders_partitions_when_both_roles_are_declared():
    g = np.random.default_rng(0)
    n = 400
    origin = pd.Timestamp("2023-01-01") + pd.to_timedelta(np.arange(n) // 4, unit="D")
    horizon = pd.to_timedelta(g.integers(1, 60, n), unit="D")  # observation time far after the decision
    d = pd.DataFrame({"origin": origin, "obs": origin + horizon, "x": g.normal(size=n), "y": g.normal(size=n)})
    r = lens.audit(
        d,
        target="y",
        task="regression",
        roles={"origin": "origin", "time": "obs"},
        deployment="future",
        modules=["integrity"],
        **OFF,
    )
    sp = r.tables["split_positions"]
    pos = {s: sp.query("split == @s").row_position.to_numpy() for s in ("reference", "evaluation")}
    assert d.origin.iloc[pos["reference"]].max() < d.origin.iloc[pos["evaluation"]].min()
    assert _finding(r, "split", "deployment_contract").metrics["ordering_column"] == "origin"


def test_delayed_labels_are_purged_at_every_stage_boundary():
    n = 300
    day = pd.date_range("2022-01-01", periods=n)
    g = np.random.default_rng(3)
    d = pd.DataFrame(
        {"day": day, "label_at": day + pd.Timedelta(days=45), "x": g.normal(size=n), "y": g.normal(size=n)}
    )
    r = lens.audit(
        d,
        target="y",
        task="regression",
        roles={"time": "day", "target_available": "label_at"},
        deployment="future",
        modules=["integrity"],
        **OFF,
    )
    sp = r.tables["split_positions"]
    a, b, c = (sp.query("split == @s").row_position.to_numpy() for s in ("reference", "discovery", "evaluation"))
    assert (d.label_at.iloc[a] <= d.day.iloc[b].min()).all()  # usable when discovery queries are made
    assert (d.label_at.iloc[b] <= d.day.iloc[c].min()).all()  # usable at the evaluation start
    m = _finding(r, "split", "deployment_contract").metrics
    assert m["purged_reference_rows"] > 0 and m["purged_discovery_rows"] > 0


def test_unknown_label_availability_is_never_treated_as_available():
    n = 300
    t = pd.date_range("2021-01-01", periods=n)
    d = pd.DataFrame(
        {"day": t, "avail": t + pd.Timedelta(days=1), "x": np.arange(n, dtype=float), "y": np.arange(n, dtype=float)}
    )
    d.loc[0:19, "avail"] = pd.NaT
    r = lens.audit(
        d,
        target="y",
        task="regression",
        roles={"time": "day", "target_available": "avail"},
        deployment="future",
        modules=["integrity"],
        **OFF,
    )
    a = r.tables["split_positions"].query("split == 'reference'").row_position
    assert d.avail.iloc[a].notna().all()
    m = _finding(r, "split", "deployment_contract").metrics
    assert m["unknown_label_availability_rows"] == 20


def test_as_of_pools_respect_label_delay_inside_entity_scope():
    d = _entity_panel()
    d["label_at"] = d.when + pd.Timedelta(days=5)
    r = _scope(d, {"entity": "e", "time": "when", "target_available": "label_at"})
    m = _finding(r, "entity_scope", "shared_structure").metrics
    assert m["as_of_pairs_violating"] == 0 and m["time_order_respected"] is True
    # Fewer eligible pool rows than without the delay: the delay is actually applied to the pools.
    plain = _finding(
        _scope(d.drop(columns="label_at"), {"entity": "e", "time": "when"}), "entity_scope", "shared_structure"
    ).metrics
    assert m["as_of_pairs_checked"] < plain["as_of_pairs_checked"]


def test_embargo_applies_to_the_decision_origin():
    n = 300
    origin = pd.date_range("2022-01-01", periods=n)
    d = pd.DataFrame({"origin": origin, "x": np.arange(n, dtype=float), "y": np.arange(n, dtype=float)})
    ref, disc, ev = np.arange(0, 140), np.arange(150, 220), np.arange(230, 300)
    r = lens.audit(
        d,
        target="y",
        task="regression",
        roles={"origin": "origin"},
        deployment="future",
        split=Split("forward", ref, disc, ev, embargo="5D"),
        modules=["integrity"],
        **OFF,
    )
    assert _finding(r, "split", "deployment_contract").metrics["chronology_verified"] is True
    with pytest.raises(ValueError, match="embargo"):
        lens.audit(
            d,
            target="y",
            task="regression",
            roles={"origin": "origin"},
            deployment="future",
            split=Split("forward", ref, disc, ev, embargo="30D"),
            modules=["integrity"],
            **OFF,
        )
