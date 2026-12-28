import unittest
import numpy as np
import pandas as pd
from caramelab.lens import audit, Split
from caramelab.lens.information import pair_information, discretize, choose_pairs, marginal_information
from caramelab.lens.contrast_structure import audit_contrast_structure
from caramelab.lens.report import Report


class TestInformation(unittest.TestCase):
    def test_xor_exact(self):
        a = np.tile([0, 0, 1, 1], 100)
        b = np.tile([0, 1, 0, 1], 100)
        y = a ^ b
        d = pair_information(a, b, y, 2, 2, 2)
        self.assertAlmostEqual(d["x_mi"], 0)
        self.assertAlmostEqual(d["z_mi"], 0)
        self.assertAlmostEqual(d["joint_mi"], 1)
        self.assertAlmostEqual(d["interaction_raw"], 1)
        self.assertGreater(d["interaction_adjusted"], 0.99)

    def test_redundant_pair(self):
        a = np.tile([0, 1], 200)
        d = pair_information(a, a, a, 2, 2, 2)
        self.assertAlmostEqual(d["interaction_raw"], -1)

    def test_common_support(self):
        a = np.tile([0, 0, 1, 1], 100)
        b = np.tile([0, 1, 0, 1], 100)
        y = a ^ b
        b[:80] = -1
        self.assertEqual(pair_information(a, b, y, 2, 2, 2)["n"], 320)

    def test_reference_bins_and_category(self):
        d = pd.Series(["a", "b", "a", "c", None])
        c, l = discretize(d, np.arange(3), np.arange(5))
        self.assertEqual(l, ["a", "b"])
        np.testing.assert_array_equal(c, [0, 1, 0, -1, -1])
        c, l = discretize(pd.Series([0.0, 1.0, 0.0, 5.0, np.nan]), np.arange(3), np.arange(5))
        np.testing.assert_array_equal(c, [0, 1, 0, -1, -1])

    def test_pair_budget(self):
        p = list(choose_pairs(5, 50, 1))
        self.assertEqual(len(p), 10)
        self.assertEqual(len(set(p)), 10)
        self.assertTrue(all(i < j < 5 for i, j in p))
        p = list(choose_pairs(500, 30, 1))
        self.assertEqual(len(p), 30)
        self.assertEqual(p, list(choose_pairs(500, 30, 1)))

    def test_sparse_abstain(self):
        a = np.zeros(50, int)
        self.assertIsNone(pair_information(a, a, a, 2, 2, 2))
        self.assertIsNone(marginal_information(a, a, 2, 2))

    def test_integrated_xor_selection(self):
        rng = np.random.default_rng(6)
        n = 1200
        a = rng.integers(0, 2, n)
        b = rng.integers(0, 2, n)
        d = pd.DataFrame({"a": a, "b": b, "noise": rng.normal(size=n), "target": a ^ b})
        split = Split("iid", np.arange(400), np.arange(400, 800), np.arange(800, 1200))
        r = audit(d, target="target", task="classification", split=split)
        t = r.tables["interaction_selected"].iloc[0]
        self.assertEqual({t.feature_a, t.feature_b}, {"a", "b"})
        self.assertGreater(t.evaluation_interaction_adjusted, 0.9)
        self.assertIn("interaction_cells", r.tables)

    def test_known_contrast_structure(self):
        n = 900
        gate = np.tile([0, 1], 450)
        rng = np.random.default_rng(8)
        df = pd.DataFrame({"gate": gate, "noise": rng.normal(size=n)})
        dis = np.arange(300, 600)
        ev = np.arange(600, 900)
        dist = np.ones(300)
        ties = np.zeros(300, bool)
        r = Report("test", {})
        audit_contrast_structure(
            r,
            df,
            list(df),
            np.arange(300),
            dis,
            ev,
            gate[dis].astype(float),
            gate[ev].astype(float),
            dist,
            dist,
            ties,
            ties,
        )
        self.assertEqual(r.tables["contrast_contexts"].iloc[0].context, "gate")
        self.assertAlmostEqual(r.tables["contrast_contexts"].iloc[0].evaluation_eta2, 1)

    def test_unsafe_gates_joint(self):
        d = pd.DataFrame({"a": np.arange(300), "b": np.arange(300) % 3, "y": np.arange(300) % 2})
        r = audit(d, target="y", task="classification", availability={"a": {"post_outcome": True}})
        self.assertNotIn("interaction_selected", r.tables)
        self.assertTrue(any(f.engine == "information" and f.status == "unsupported" for f in r.findings))
