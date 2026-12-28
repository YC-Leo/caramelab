import unittest
import numpy as np
import pandas as pd
from caramelab.lens import audit, Ambiguity, Budget, Split, Report
from caramelab.lens.ambiguity import (
    panel_metrics,
    reference_panels,
    contrast_plan,
    evaluate_plan,
    panel_frame,
    audit_ambiguity,
)
from caramelab.lens.geometry import encode
from caramelab.lens.schema import finite


class TestAmbiguity(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(91)
        n = 1500
        self.d = pd.DataFrame(self.rng.normal(size=(n, 4)), columns=list("abcd"))
        self.d["y"] = self.d.a**2 + 0.1 * self.rng.normal(size=n)
        self.groups = [np.arange(i, i + 500) for i in (0, 500, 1000)]
        self.split = Split("iid", *self.groups)
        self.cfg = Ambiguity()

    def direct(self, d=None, cfg=None, mode="iid", time=None, entity=None, groups=None):
        df = self.d if d is None else d
        g = self.groups if groups is None else groups
        cols = [c for c in df if c not in ("y", time, entity)]
        X, v, _, err = encode(df, cols, g[0], Budget())
        self.assertIsNone(err)
        ref, dis, ev = [i[v[i]] for i in g]
        y = finite(df.y)
        sc = np.std(y[ref])
        r = Report("test", {"target": "y"})
        audit_ambiguity(
            r,
            df,
            cols,
            X,
            g,
            ref,
            dis,
            ev,
            y,
            np.isfinite(y),
            "regression",
            sc,
            mode,
            time,
            entity,
            Budget(),
            cfg or self.cfg,
        )
        return r

    def test_pair_identity_regression(self):
        y = np.array([2.0, 3.0, 4.0, 7.0, 8.0, 6.0])
        q = np.array([5])
        a = np.array([[0, 1, 2]])
        b = np.array([[3, 4]])
        m = panel_metrics(y, q, a, b, "regression", 2.0)
        self.assertAlmostEqual(
            m["reference_ambiguity"][0], np.mean(0.5 * ((y[a][:, :, None] - y[b][:, None, :]) / 2) ** 2)
        )
        self.assertAlmostEqual(m["query_excess"][0], m["query_disagreement"][0] - m["reference_ambiguity"][0])
        np.testing.assert_allclose(m["reference_ambiguity"], m["within_panel_ambiguity"] + m["between_panel_ambiguity"])

    def test_pair_identity_classification(self):
        y = np.array(["a", "a", "b", "a", "b", "b", "a"])
        q = np.array([6])
        a = np.array([[0, 1, 2]])
        b = np.array([[3, 4, 5]])
        m = panel_metrics(y, q, a, b, "classification", 1)
        self.assertAlmostEqual(m["reference_ambiguity"][0], np.mean(y[a][:, :, None] != y[b][:, None, :]))
        self.assertEqual(m["contradiction_score"][0], 0)
        np.testing.assert_allclose(m["reference_ambiguity"], m["within_panel_ambiguity"] + m["between_panel_ambiguity"])

    def test_concordant_contradiction(self):
        y = np.array(["a"] * 10 + ["b"])
        q = np.array([10])
        a = np.arange(5)[None, :]
        b = np.arange(5, 10)[None, :]
        m = panel_metrics(y, q, a, b, "classification", 1)
        self.assertEqual(m["reference_ambiguity"][0], 0)
        self.assertEqual(m["contradiction_score"][0], 1)
        self.assertEqual(m["query_excess"][0], 1)

    def test_disjoint_panels(self):
        r = self.direct()
        p = r.tables["ambiguity_panel_positions"]
        self.assertFalse(p.row_position.duplicated().any())
        self.assertTrue(set(p.row_position) <= set(self.groups[0]))

    def test_group_panels(self):
        df = self.d.assign(g=np.arange(len(self.d)) // 50)
        a, b, _ = reference_panels(df, self.groups[0], "group", None, "g", Budget(), self.rng)
        self.assertFalse(set(df.g.iloc[a]) & set(df.g.iloc[b]))

    def test_time_panels(self):
        df = self.d.assign(t=pd.date_range("2020", periods=len(self.d), freq="h"))
        a, b, _ = reference_panels(df, self.groups[0], "forward", "t", None, Budget(), self.rng)
        self.assertLess(df.t.iloc[a].max(), df.t.iloc[b].min())

    def test_ties_abstain(self):
        y = np.arange(12, dtype=float)
        q = np.array([11])
        a = np.arange(6)[None, :]
        b = np.arange(5, 11)[None, :]
        f, _ = panel_frame(y, q, (a, np.zeros((1, 6)), b, np.zeros((1, 6))), 5, "regression", 1.0)
        self.assertFalse(f.eligible.iloc[0])

    def test_fixed_context_plan(self):
        code = np.tile(np.repeat([0, 1], 20), 3)
        band = np.repeat([0, 1, 2], 40)
        z = code.astype(float)
        keep = np.ones(len(z), bool)
        p = contrast_plan(code, band, z, keep, 10)
        self.assertAlmostEqual(p["discovery_gap"], 1.0)
        effect, ci, lo, hi = evaluate_plan(code, band, 1 - z, keep, p, 10, 199, self.rng)
        self.assertAlmostEqual(effect, -1.0)
        np.testing.assert_allclose(ci, [-1.0, -1.0])
        keep[band == 2] = False
        self.assertIsNone(evaluate_plan(code, band, z, keep, p, 10)[0])

    def test_no_overlap_no_plan(self):
        code = np.repeat([0, 1], 60)
        band = code.copy()
        z = code.astype(float)
        self.assertIsNone(contrast_plan(code, band, z, np.ones(120, bool), 10))

    def test_multiscale_common_scope(self):
        t = self.direct().tables["ambiguity_scale_common"]
        for _, g in t.groupby("partition"):
            self.assertEqual(g.n.nunique(), 1)

    def test_actual_missing_mask(self):
        d = self.d.copy()
        d.loc[500:649, "b"] = np.nan
        d.loc[1000:1149, "b"] = np.nan
        r = self.direct(d)
        z = r.tables["ambiguity_missing_projection"]
        self.assertEqual(len(z), 6)
        for _, g in z.groupby("partition"):
            self.assertEqual(
                g.loc[g.scope == "complete_full", "n"].iloc[0], g.loc[g.scope == "complete_projected", "n"].iloc[0]
            )
        self.assertEqual(r.tables["ambiguity_missing_mask"].loc[lambda x: x.masked, "feature"].tolist(), ["b"])
        self.assertTrue(d.b.isna().sum() == 300)

    def test_block_provenance(self):
        r = audit(self.d, target="y", task="regression", split=self.split, availability={"a": {"post_outcome": True}})
        self.assertNotIn("ambiguity_rows", r.tables)

    def test_unsupervised(self):
        r = audit(self.d.drop(columns="y"), split=self.split)
        self.assertNotIn("ambiguity_rows", r.tables)

    def test_optout_old_metrics(self):
        a = audit(self.d, target="y", task="regression", split=self.split, ambiguity=None)
        b = audit(self.d, target="y", task="regression", split=self.split)
        self.assertNotIn("ambiguity_rows", a.tables)
        for n in a.tables:
            pd.testing.assert_frame_equal(a.tables[n], b.tables[n])

    def test_bootstrap_requires_iid_declaration(self):
        r = self.direct(cfg=Ambiguity(bootstrap_reps=199))
        f = [x for x in r.findings if x.code == "context_contrast"]
        if f:
            self.assertFalse(f[0].metrics["bootstrap_eligible"])
        self.assertFalse(
            self.direct(cfg=Ambiguity(bootstrap_reps=199, assume_iid_queries=True), mode="forward", time=None)
            .tables.get("ambiguity_contexts", pd.DataFrame())
            .get("ci_low", pd.Series(dtype=float))
            .notna()
            .any()
        )

    def test_four_panels_disjoint(self):
        r = self.direct()
        p = r.tables["ambiguity_replication_positions"]
        self.assertEqual(len(p.panel.unique()), 4)
        self.assertFalse(p.row_position.duplicated().any())
        self.assertTrue(set(p.row_position) <= set(self.groups[0]))

    def test_reference_replication_no_evaluation_selection(self):
        a = self.direct()
        d = self.d.copy()
        d.loc[1000:, "y"] = self.rng.permutation(d.loc[1000:, "y"].to_numpy())
        b = self.direct(d)
        x = a.tables.get("ambiguity_replication")
        z = b.tables.get("ambiguity_replication")
        self.assertIsNotNone(x)
        self.assertIsNotNone(z)
        pd.testing.assert_frame_equal(
            x[["channel", "context", "low_bin", "high_bin", "discovery_gap"]],
            z[["channel", "context", "low_bin", "high_bin", "discovery_gap"]],
        )

    def test_dependent_reference_replication_abstains(self):
        d = self.d.assign(t=pd.date_range("2020", periods=len(self.d), freq="h"))
        r = self.direct(d, mode="forward", time="t")
        self.assertNotIn("ambiguity_replication_positions", r.tables)

    def test_config(self):
        for kw in [{"neighbors": 2}, {"bootstrap_reps": 100}, {"min_stratum": 0}, {"missing_mask": 1}]:
            with self.assertRaises(ValueError):
                Ambiguity(**kw)


if __name__ == "__main__":
    unittest.main()
