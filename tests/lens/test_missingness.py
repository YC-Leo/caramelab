import unittest
import numpy as np
import pandas as pd
from caramelab.lens import audit, Split
from caramelab.lens.missingness import missingness_target_table, missing_jaccard
from caramelab.lens.statistics import pooled_margin


class TestMissingness(unittest.TestCase):
    def setUp(self):
        n = 400
        self.y = np.arange(n) % 2
        self.a = np.arange(200)
        self.b = np.arange(200, 300)
        self.c = np.arange(300, 400)
        self.d = pd.DataFrame(
            {
                "target": self.y,
                "x": np.arange(n, dtype=float),
                "z": np.arange(n, dtype=float),
                "rare": np.arange(n, dtype=float),
                "present": np.arange(n, dtype=float),
            }
        )
        self.d.loc[self.y == 1, ["x", "z"]] = np.nan
        self.d.loc[0, "rare"] = np.nan

    def test_perfect_target_association(self):
        t = missingness_target_table(
            self.d, ["x", "rare", "present"], "target", "classification", self.a, self.c
        ).set_index("feature")
        self.assertAlmostEqual(t.loc["x", "reference_effect"], 1)
        self.assertAlmostEqual(t.loc["x", "evaluation_effect"], 1)
        self.assertTrue(np.isnan(t.loc["rare", "reference_effect"]))
        self.assertTrue(np.isnan(t.loc["present", "reference_effect"]))

    def test_jaccard(self):
        t = missing_jaccard(self.d, ["x", "z", "present"]).set_index("feature")
        self.assertEqual(t.loc["x", "missing:z"], 1)
        self.assertEqual(t.loc["x", "missing:present"], 0)
        self.assertTrue(np.isnan(t.loc["present", "missing:present"]))

    def test_integration_geometry_abstains(self):
        r = audit(self.d, target="target", task="classification", split=Split("iid", self.a, self.b, self.c))
        self.assertIn("missingness_target", r.tables)
        self.assertIn("missingness_jaccard", r.tables)
        self.assertFalse(any(f.code == "unresolved_contrasts" and f.status == "descriptive" for f in r.findings))

    def test_regression_target_missing_excluded(self):
        d = self.d.copy()
        d["target"] = np.arange(len(d), dtype=float)
        d.loc[:9, "target"] = np.nan
        t = missingness_target_table(d, ["x"], "target", "regression", self.a, self.c)
        self.assertEqual(t.reference_missing.iloc[0] + t.reference_observed.iloc[0], 190)
        self.assertTrue(0 <= t.reference_effect.iloc[0] <= 1)

    def test_pooled_margin_equivalence_and_abstention(self):
        y = np.array(["a", "a", "b", "a", "c"])
        m, alt, unseen = pooled_margin(y, np.array([0, 1, 2]), np.array([3, 4]), np.array([[0, 1, 2], [0, 1, 2]]))
        self.assertAlmostEqual(m[0], -1 / 3)
        self.assertEqual(alt[0], "b")
        self.assertTrue(np.isnan(m[1]))
        self.assertIsNone(alt[1])
        self.assertTrue(unseen[1])
