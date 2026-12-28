import unittest
import numpy as np
import pandas as pd
from caramelab.lens import audit, Budget, Sensitivity
from caramelab.lens.sensitivity import audit_sensitivity
from caramelab.lens.report import Report
import caramelab
from caramelab import lens

B = Budget(reference=240, discovery=100, evaluation=100, geometry=60, saturation_reference=120, saturation_queries=60)
C = Sensitivity(reference_per_panel=80, query_rows=60, neighbors=(5, 10))


class TestSensitivity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(102)
        cls.x = pd.DataFrame(rng.normal(size=(480, 6)), columns=list("abcdef"))
        cls.x["target"] = 3 * cls.x.a + cls.x.b
        cls.r = audit(cls.x, target="target", task="regression", budget=B, sensitivity=C)

    def test_version_is_caramelab_version(self):
        self.assertIs(lens.audit, lens.core.audit)
        self.assertEqual(lens.__version__, caramelab.__version__)

    def test_common_scope(self):
        t = self.r.tables["sensitivity_grid"]
        self.assertEqual(len(t), 24)
        self.assertTrue(t.groupby("partition").eligible_n.nunique().eq(1).all())
        p = self.r.tables["sensitivity_positions"]
        self.assertTrue(p.row_position.is_unique)
        self.assertTrue((t.query_n == 60).all())

    def test_euclidean_identity(self):
        t = self.r.tables["sensitivity_grid"].query("metric=='euclidean'")
        self.assertTrue((t.overlap_euclidean == 1).all())

    def test_global_reference_matched(self):
        t = self.r.tables["sensitivity_grid"]
        self.assertTrue(t.groupby(["partition", "panel"]).global_pair_loss.nunique().eq(1).all())
        np.testing.assert_allclose(t.contrast_gain, 1 - t.local_pair_loss / t.global_pair_loss)

    def test_signal(self):
        t = self.r.tables["sensitivity_grid"].query("partition=='evaluation'")
        self.assertGreater(t.contrast_gain.min(), 0.1)

    def test_no_target(self):
        t = audit(self.x.drop(columns="target"), budget=B, sensitivity=C).tables["sensitivity_grid"]
        self.assertTrue(t.contrast_gain.isna().all())
        self.assertFalse(t.overlap_euclidean.isna().all())

    def test_disabled(self):
        r = audit(self.x, target="target", task="regression", budget=B, sensitivity=None)
        self.assertNotIn("sensitivity_grid", r.tables)
        for name in set(r.tables) & set(self.r.tables):
            pd.testing.assert_frame_equal(r.tables[name], self.r.tables[name])

    def test_ties_abstain(self):
        x = np.tile([1.0, 2.0], 200).reshape(-1, 1)
        r = Report("ties", {})
        audit_sensitivity(
            r,
            x,
            [np.arange(80), np.arange(80, 140), np.arange(140, 200)],
            pd.DataFrame({"x": x[:, 0]}),
            None,
            "unsupervised",
            C,
            B,
        )
        self.assertEqual(r.findings[-1].status, "inconclusive")

    def test_zero_vectors_excluded(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(240, 3))
        x[::8] = 0
        r = Report("zero", {})
        audit_sensitivity(
            r,
            x,
            [np.arange(120), np.arange(120, 180), np.arange(180, 240)],
            pd.DataFrame(x),
            None,
            "unsupervised",
            C,
            B,
        )
        p = r.tables["sensitivity_positions"]
        self.assertTrue((p.row_position % 8 != 0).all())

    def test_small_sample(self):
        r = Report("small", {})
        x = np.ones((90, 2))
        audit_sensitivity(
            r, x, [np.arange(30), np.arange(30, 60), np.arange(60, 90)], pd.DataFrame(x), None, "unsupervised", C, B
        )
        self.assertEqual(r.findings[-1].status, "unsupported")

    def test_config(self):
        for kwargs in [
            {"metrics": ("cosine", "euclidean")},
            {"neighbors": (20, 5)},
            {"panels": 1},
            {"query_rows": True},
        ]:
            with self.assertRaises(ValueError):
                Sensitivity(**kwargs)

    def test_assessment_links(self):
        a = self.r.assess()
        iss = [i for i in a["issues"] if i["id"] == "diagnostic_sensitivity"]
        self.assertEqual(len(iss), 1)
        self.assertIn("sensitivity_grid", iss[0]["supporting_tables"])

    def test_target_missing_excluded(self):
        df = self.x.copy()
        df.loc[:49, "target"] = np.nan
        r = audit(df, target="target", task="regression", budget=B, sensitivity=C)
        self.assertTrue((r.tables["sensitivity_positions"].row_position >= 50).all())

    def test_forced_block(self):
        r = audit(self.x, target="target", task="regression", budget=B, sensitivity=C, require_availability=True)
        self.assertNotIn("sensitivity_grid", r.tables)
        self.assertEqual([f for f in r.findings if f.engine == "sensitivity"][0].status, "unsupported")


if __name__ == "__main__":
    unittest.main()
