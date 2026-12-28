import unittest
import numpy as np
import pandas as pd
from caramelab.lens import audit, Budget, Representation
from caramelab.lens.geometry import encode
from caramelab.lens.representation import (
    geometry_rows,
    graph_stats,
    product_shuffle,
    mmd_test,
    mmd_stat,
    ranking,
    fidelity_rows,
)

B = Budget(reference=200, discovery=100, evaluation=100, geometry=80, saturation_reference=100, saturation_queries=80)


class RepresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(183)
        cls.x = pd.DataFrame(cls.rng.normal(size=(360, 8)), columns=list("abcdefgh"))
        cls.r = audit(
            cls.x,
            budget=B,
            representations={
                "reordered": cls.x[cls.x.columns[::-1]],
                "collapsed": pd.DataFrame({"x": cls.x.a}),
                "constant": pd.DataFrame({"c": 1}, index=cls.x.index),
            },
        )

    def test_no_target(self):
        self.assertEqual(self.r.metadata["predictors_trained"], 0)
        self.assertIsNone(self.r.metadata["target"])
        self.assertTrue(self.r.tables["representation_joint_shift"].p_raw.isna().all())

    def test_invariance(self):
        t = self.r.tables["representation_comparison"].query("representation=='reordered'")
        for c in ["overlap", "trustworthiness", "continuity", "rank_correlation"]:
            np.testing.assert_allclose(t[c], 1.0, atol=1e-10)

    def test_collapse(self):
        t = self.r.tables["representation_comparison"].query("representation=='collapsed'")
        self.assertTrue((t.overlap < 0.5).all())

    def test_scope(self):
        t = self.r.tables["representation_view_scope"].set_index("representation")
        self.assertEqual(t.loc["constant", "status"], "unsupported")

    def test_wrong_rows(self):
        with self.assertRaises(ValueError):
            audit(self.x, representations={"bad": self.x.iloc[::-1]})

    def test_duplicate_baseline_index(self):
        x = self.x.copy()
        x.index = np.zeros(len(x))
        with self.assertRaises(ValueError):
            audit(x, representations={"bad": x})

    def test_reserved_name(self):
        with self.assertRaises(ValueError):
            audit(self.x, representations={"baseline": self.x})

    def test_strict_provenance(self):
        with self.assertRaises(ValueError):
            audit(self.x, representations={"view": self.x}, require_availability=True)

    def test_disable(self):
        r = audit(self.x, budget=B, representation=None)
        self.assertNotIn("representation_scales", r.tables)

    def test_supervised_variant_refused(self):
        with self.assertRaises(ValueError):
            audit(self.x, target="a", task="regression", representations={"view": self.x})

    def test_rectangular_rank_hand(self):
        a = np.arange(1.0, 7.0)[None, :]
        b = a[:, ::-1]
        t = fidelity_rows(ranking(a, 2), ranking(b, 2), 2)
        for c in ["overlap", "trustworthiness", "continuity"]:
            self.assertAlmostEqual(t[c].iloc[0], 0.0)

    def test_tie(self):
        a = np.array([[1, 2, 2, 4, 5, 6.0]])
        self.assertFalse(ranking(a, 2)[1][0])

    def test_plane_dimension(self):
        rng = np.random.default_rng(9)
        z = rng.uniform(size=(2000, 2)) @ rng.normal(size=(2, 128))
        f, _ = geometry_rows(z, np.arange(1200), np.arange(1200, 2000))
        m = f.two_nn_valid
        dim = m.sum() / f.loc[m, "log_two_nn_ratio"].sum()
        self.assertTrue(1.5 < dim < 2.5, dim)

    def test_duplicates_invalid(self):
        z = np.random.default_rng(4).normal(size=(100, 4))
        z[60] = z[0]
        f, _ = geometry_rows(z, np.arange(60), np.arange(60, 100))
        self.assertFalse(f.two_nn_valid.iloc[0])

    def test_graph_two_groups(self):
        rng = np.random.default_rng(5)
        z = np.r_[rng.normal(size=(50, 2)), rng.normal(size=(50, 2)) + 100]
        t = graph_stats(z)
        self.assertLessEqual(t[-1]["largest_component_fraction"], 0.5)
        self.assertGreaterEqual(t[-1]["components_at_least_5"], 2)

    def test_product_blocks(self):
        df = pd.DataFrame({"a": np.arange(100.0), "b": ["a", "b", "c", "d"] * 25})
        z, v, s, err = encode(df, list(df), np.arange(100), B)
        p = product_shuffle(z, s, np.random.default_rng(1))
        np.testing.assert_allclose(p[:, 1:].sum(1), 1 / np.sqrt(2))
        np.testing.assert_allclose(np.sort(p[:, 0]), np.sort(z[:, 0]))

    def test_mmd_quadratic_identity(self):
        z = np.arange(12.0).reshape(6, 2) / 10
        K = (z @ z.T / 2) ** 2
        diff = z[:3].T @ z[:3] / 3 - z[3:].T @ z[3:] / 3
        self.assertAlmostEqual(mmd_stat(K, 3), np.sum(diff**2) / 4)

    def test_mmd_shift_reproducible(self):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(450, 2))
        x[:, 1] = x[:, 0] + 0.01 * x[:, 1]
        x[300:, 1] *= -1
        cfg = Representation(permutations=199, assume_iid=True, mmd_rows=100)

        def run():
            return mmd_test(
                x, np.arange(150), np.arange(150, 300), np.arange(300, 450), cfg, B, np.random.default_rng(9), True
            )[0]

        a = run()
        pd.testing.assert_frame_equal(a, run())
        self.assertTrue(a.reject_holm.iloc[1])

    def test_forward_refuses_iid(self):
        x = self.x.assign(time=pd.date_range("2020", periods=len(self.x), freq="h"))
        r = audit(x, roles={"time": "time"}, budget=B, representation=Representation(permutations=99, assume_iid=True))
        self.assertTrue(r.tables["representation_joint_shift"].p_raw.isna().all())

    def test_common_missing_rows(self):
        x = self.x.copy()
        x.iloc[:45, 0] = np.nan
        r = audit(self.x, budget=B, representations={"missing": x})
        p = r.tables["representation_view_positions"]
        self.assertTrue((p.row_position >= 45).all())

    def test_assessment_evidence(self):
        ids = {i["id"] for i in self.r.assess()["issues"]}
        self.assertIn("representation_views", ids)
        self.assertIn("representation_shift", ids)


if __name__ == "__main__":
    unittest.main()
