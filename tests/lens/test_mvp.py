import unittest
import tempfile
import json
from pathlib import Path
import numpy as np
import pandas as pd
from caramelab.lens import audit, Split, Budget, SCHEMA_VERSION
from caramelab.lens.core import encode, choose_split


class TestMVP(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        n = 240
        self.df = pd.DataFrame(
            {
                "x": rng.normal(size=n),
                "z": rng.normal(size=n),
                "category": rng.choice(["a", "b", "c"], n),
                "y": rng.integers(0, 3, n),
            }
        )
        self.split = Split("iid", np.arange(120), np.arange(120, 180), np.arange(180, 240))

    def find(self, r, code):
        return next(f for f in r.findings if f.code == code)

    def test_mixed(self):
        r = audit(self.df, target="y", task="classification", split=self.split)
        self.assertEqual(r.metadata["encoded_dimensions"], 5)
        self.assertEqual(r.metadata["predictors_trained"], 0)
        self.assertEqual(self.find(r, "pooled_margin").status, "descriptive")

    def test_unsupervised(self):
        r = audit(self.df.drop(columns="y"), split=self.split)
        self.assertEqual(self.find(r, "marginal_association").status, "not_applicable")
        self.assertTrue("spectrum" in r.tables)
        self.assertNotIn("label_review", r.tables)

    def test_reference_scale(self):
        d = pd.DataFrame({"x": [0.0, 2.0, 100.0], "c": ["a", "b", "unknown"]})
        z, v, s, e = encode(d, ["x", "c"], np.array([0, 1]), Budget())
        np.testing.assert_allclose(z[:, 0], [-1, 1, 99])
        self.assertFalse(v[2])
        self.assertIsNone(e)

    def test_no_target_matching(self):
        df = self.df.copy()
        r = audit(df, target="y", task="classification", split=self.split)
        df.y = np.roll(df.y, 3)
        r2 = audit(df, target="y", task="classification", split=self.split)
        np.testing.assert_allclose(
            r.tables["local_contrasts"].visible_distance, r2.tables["local_contrasts"].visible_distance
        )

    def test_duplicate_candidate(self):
        d = self.df[["x", "z", "y"]]
        cand = d[["x", "z"]].rename(columns={"x": "copy_x", "z": "copy_z"})
        r = audit(
            d,
            target="y",
            task="classification",
            split=self.split,
            candidate_features=cand,
            candidate_groups={"duplicate": ["copy_x", "copy_z"]},
        )
        self.assertAlmostEqual(r.tables["candidate_evidence"].heldout_gain.iloc[0], 0)

    def test_missing(self):
        d = self.df.copy()
        d.loc[:100, "x"] = np.nan
        d.loc[:100, "z"] = np.inf
        r = audit(d, target="y", task="classification", split=self.split)
        self.assertEqual(self.find(r, "feature_integrity").metrics["missing_entries"], 202)
        self.assertEqual(self.find(r, "insufficient_support").status, "inconclusive")
        self.assertIn("co_missingness", r.tables)

    def test_late(self):
        d = self.df.copy()
        d["time"] = pd.date_range("2020", periods=len(d), freq="h")
        d["known"] = d.time + pd.Timedelta(hours=1)
        r = audit(
            d, target="y", task="classification", roles={"time": "time"}, availability={"x": {"available_at": "known"}}
        )
        self.assertEqual(self.find(r, "availability").priority, "critical")
        self.assertEqual(self.find(r, "availability").metrics["late_entries"], 240)
        self.assertNotIn("local_contrasts", r.tables)

    def test_bad_split(self):
        with self.assertRaises(ValueError):
            audit(self.df, target="y", task="classification", split=Split("iid", [0, 1], [1, 2], [3]))

    def test_group_leak(self):
        d = self.df.copy()
        d["group"] = np.arange(len(d)) % 10
        with self.assertRaises(ValueError):
            audit(
                d,
                target="y",
                task="classification",
                roles={"entity": "group"},
                split=Split("group", *[self.split.reference, self.split.discovery, self.split.evaluation]),
            )

    def test_group_auto(self):
        d = self.df.copy()
        d["group"] = np.arange(len(d)) % 10
        p, m = choose_split(d, Split(), "time" if False else None, "group", Budget())
        self.assertEqual(m, "group")
        self.assertFalse(set(d.group.iloc[p[0]]) & set(d.group.iloc[p[2]]))

    def test_time_wrong_order(self):
        d = self.df.copy()
        d["time"] = pd.date_range("2020", periods=240, freq="h")
        with self.assertRaises(ValueError):
            audit(
                d,
                target="y",
                task="classification",
                roles={"time": "time"},
                split=Split("forward", self.split.evaluation, self.split.discovery, self.split.reference),
            )

    def test_candidate_alignment(self):
        d = self.df.copy()
        c = pd.DataFrame({"new": np.zeros(240)}, index=np.arange(1, 241))
        with self.assertRaises(ValueError):
            audit(d, target="y", task="classification", split=self.split, candidate_features=c)

    def test_budget(self):
        r = audit(self.df, target="y", task="classification", split=self.split, budget=Budget(max_features=1))
        self.assertEqual(self.find(r, "budget").status, "unsupported")
        self.assertIn("feature_profile", r.tables)

    def test_all_constant(self):
        r = audit(pd.DataFrame({"x": np.ones(240)}), split=self.split)
        self.assertEqual(self.find(r, "geometry_unavailable").status, "unsupported")

    def test_regression(self):
        d = self.df.copy()
        d.y = d.x * 2 + d.z * 0.5
        r = audit(d, target="y", task="regression", split=self.split)
        self.assertIn("reference target variance", self.find(r, "unresolved_contrasts").metrics["loss_definition"])

    def test_bundle(self):
        r = audit(self.df, target="y", task="classification", split=self.split)
        with tempfile.TemporaryDirectory() as p:
            r.to_bundle(p)
            data = json.loads((Path(p) / "evidence.json").read_text())
            self.assertEqual(data["schema_version"], SCHEMA_VERSION)
            self.assertIn("data:image/png;base64,", (Path(p) / "report.html").read_text())
            self.assertTrue((Path(p) / "feature_profile.csv").exists())


if __name__ == "__main__":
    unittest.main()
