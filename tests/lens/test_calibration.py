import unittest
import numpy as np
import pandas as pd
from caramelab.lens import audit, Calibration, Budget, Split, Report
from caramelab.lens.calibration import holm, permutations, statistic, null_effects, audit_calibration


class TestCalibration(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(19)
        n = 900
        self.groups = [np.arange(i, i + 300) for i in range(0, n, 300)]
        self.df = pd.DataFrame({"x": self.rng.normal(size=n), "z": self.rng.normal(size=n)})
        self.df["y"] = (self.df.x.abs() > 1).astype(int)
        self.cfg = Calibration(assume_exchangeable=True, permutations=199, marginal_top=2, missing_top=0, pair_top=0)

    def direct(self, df=None, cfg=None, mode="iid", time=None, entity=None, budget=None, groups=None):
        d = self.df if df is None else df
        r = Report("test", {"target": "y"})
        audit_calibration(
            r,
            d,
            [x for x in d if x not in ("y", time, entity)],
            "y",
            "classification",
            self.groups if groups is None else groups,
            mode,
            time,
            entity,
            budget or Budget(),
            cfg or self.cfg,
        )
        return r

    def test_holm(self):
        np.testing.assert_allclose(holm([0.04, 0.01, 0.03, 0.002]), [0.06, 0.03, 0.06, 0.008])
        np.testing.assert_allclose(holm([0.1, 0.1, 1]), [0.3, 0.3, 1])

    def test_null_kernel_exact(self):
        x = np.array([0, 0, 1, 1, 2, 2])
        y = np.array([0, 1, 0, 0, 1, 1])
        ys = permutations(y, 1, 20, self.rng)
        np.testing.assert_allclose(null_effects(x, y, ys, 1000000), [statistic(x, z) for z in ys], atol=1e-12)

    def test_blocks_preserve(self):
        y = np.arange(36)
        ys = permutations(y, 3, 40, self.rng)
        for row in ys:
            self.assertTrue(np.all(np.diff(row.reshape(-1, 3), axis=1) == 1))
            self.assertTrue(np.array_equal(np.sort(row), y))

    def test_nonlinear_detected(self):
        t = self.direct().tables["calibration_tests"]
        self.assertTrue(t.loc[t.feature_a == "x", "reject_holm"].iloc[0])
        self.assertTrue((t.p_raw >= 1 / 200).all())

    def test_selection_independent_of_eval_target(self):
        d = self.df.copy()
        d.loc[600:, "y"] = self.rng.permutation(d.loc[600:, "y"].to_numpy())
        a = self.direct().tables["calibration_tests"]
        b = self.direct(d).tables["calibration_tests"]
        pd.testing.assert_frame_equal(a[["kind", "feature_a", "discovery_v"]], b[["kind", "feature_a", "discovery_v"]])

    def test_no_assumption(self):
        self.assertNotIn("calibration_tests", self.direct(cfg=Calibration()).tables)

    def test_iid_refuses_time(self):
        d = self.df.assign(t=pd.date_range("2020", periods=len(self.df), freq="h"))
        self.assertNotIn("calibration_tests", self.direct(d, time="t", mode="forward").tables)

    def test_blocks_regular(self):
        d = self.df.assign(t=pd.date_range("2020", periods=len(self.df), freq="h"))
        c = Calibration(
            mode="blocks",
            assume_exchangeable=True,
            block_size=10,
            permutations=199,
            marginal_top=2,
            missing_top=0,
            pair_top=0,
        )
        r = self.direct(d, c, mode="forward", time="t")
        self.assertEqual(r.findings[-1].metrics["exchangeable_units"], 30)
        d.loc[800, "t"] = pd.Timestamp("2022")
        self.assertNotIn("calibration_tests", self.direct(d, c, mode="forward", time="t").tables)

    def test_blocks_no_target_fragment(self):
        d = self.df.assign(t=pd.date_range("2020", periods=len(self.df), freq="h"))
        d.loc[700, "y"] = np.nan
        c = Calibration(mode="blocks", assume_exchangeable=True, block_size=10)
        self.assertNotIn("calibration_tests", self.direct(d, c, mode="forward", time="t").tables)

    def test_groups_alignment(self):
        d = self.df.assign(t=pd.date_range("2020", periods=len(self.df), freq="h"), g=np.arange(len(self.df)) // 10)
        c = Calibration(
            mode="groups", assume_exchangeable=True, permutations=199, marginal_top=2, missing_top=0, pair_top=0
        )
        r = self.direct(d, c, mode="group_forward", time="t", entity="g")
        self.assertEqual(r.findings[-1].metrics["unit_size"], 10)
        d.loc[799, "t"] = pd.Timestamp("2022")
        self.assertNotIn("calibration_tests", self.direct(d, c, mode="group_forward", time="t", entity="g").tables)

    def test_unsupported_counts_in_family(self):
        d = self.df.copy()
        d.loc[600:, "x"] = 0.0
        t = self.direct(d).tables["calibration_tests"]
        self.assertEqual(len(t), 2)
        self.assertTrue(pd.isna(t.loc[t.feature_a == "x", "p_holm"].iloc[0]))
        self.assertEqual(t.loc[t.feature_a == "x", "holm_input"].iloc[0], 1.0)
        self.assertEqual(t.loc[t.feature_a == "x", "test_status"].iloc[0], "unsupported")

    def test_missing_indicator(self):
        d = self.df.copy()
        d.loc[d.y == 1, "z"] = np.nan
        c = Calibration(assume_exchangeable=True, permutations=199, marginal_top=1, missing_top=1, pair_top=0)
        t = self.direct(d, c).tables["calibration_tests"]
        self.assertTrue(t.loc[t.kind == "missing_indicator", "reject_holm"].iloc[0])

    def test_gate_integration(self):
        s = Split("iid", *self.groups)
        r = audit(
            self.df,
            target="y",
            task="classification",
            split=s,
            calibration=self.cfg,
            availability={"x": {"post_outcome": True}},
        )
        self.assertNotIn("calibration_tests", r.tables)
        r = audit(self.df, target="y", task="classification", split=s, calibration=self.cfg)
        self.assertIn("calibration_tests", r.tables)
        self.assertIn("calibrated_family", [i["id"] for i in r.assess()["issues"]])

    def test_unsupervised_no_p(self):
        r = audit(self.df.drop(columns="y"), split=Split("iid", *self.groups), calibration=self.cfg)
        self.assertNotIn("calibration_tests", r.tables)

    def test_against_scipy_contingency(self):
        from scipy.stats.contingency import association

        tab = np.array([[10, 7, 2], [2, 8, 12], [6, 3, 4]])
        x, y = np.nonzero(np.ones_like(tab))
        xx = np.repeat(x, tab.ravel())
        yy = np.repeat(y, tab.ravel())
        self.assertAlmostEqual(statistic(xx, yy), association(tab, method="cramer"))

    def test_regression_integration(self):
        d = self.df.copy()
        d["y"] = d.x**2 + 0.02 * self.rng.normal(size=len(d))
        r = audit(d, target="y", task="regression", split=Split("iid", *self.groups), calibration=self.cfg)
        self.assertTrue(r.tables["calibration_tests"].loc[lambda t: t.feature_a == "x", "reject_holm"].iloc[0])

    def test_reference_unseen_target_structured_abstains(self):
        d = self.df.assign(t=pd.date_range("2020", periods=len(self.df), freq="h"))
        d.loc[700, "y"] = 3
        c = Calibration(mode="blocks", assume_exchangeable=True, block_size=10)
        self.assertNotIn("calibration_tests", self.direct(d, c, mode="forward", time="t").tables)

    def test_config_validation(self):
        for kw in [
            {"mode": "auto"},
            {"permutations": 1},
            {"alpha": 0},
            {"marginal_top": 101},
            {"assume_exchangeable": 1},
        ]:
            with self.assertRaises(ValueError):
                Calibration(**kw)

    def test_resolution_flag(self):
        data = self.df.assign(**{f"z{i}": self.rng.normal(size=len(self.df)) for i in range(9)})
        cfg = Calibration(assume_exchangeable=True, permutations=99, marginal_top=10, missing_top=0, pair_top=0)
        r = self.direct(data, cfg)
        self.assertFalse(r.findings[-1].metrics["resolution_can_reject"])
        self.assertFalse(r.tables["calibration_tests"].reject_holm.any())


if __name__ == "__main__":
    unittest.main()
