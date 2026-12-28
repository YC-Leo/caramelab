import unittest
import numpy as np
import pandas as pd
from caramelab.lens import audit, Budget, Split


class TestSaturation(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(77)
        self.n = 900
        n = self.n
        self.a = r.integers(0, 2, n)
        self.b = r.integers(0, 2, n)
        self.frame = pd.DataFrame({"n1": r.normal(size=n), "n2": r.normal(size=n), "y": self.a ^ self.b})
        self.cand = pd.DataFrame({"a": self.a, "b": self.b, "n3": r.normal(size=n)})
        self.split = Split("iid", np.arange(300), np.arange(300, 600), np.arange(600, n))

    def audit(self, frame=None, **kw):
        return audit(self.frame if frame is None else frame, target="y", task="classification", split=self.split, **kw)

    def test_pair_lookahead(self):
        r = self.audit(candidate_features=self.cand, candidate_groups={"a": ["a"], "b": ["b"], "noise": ["n3"]})
        p = r.tables["saturation_path"]
        self.assertIn("a", p.iloc[1].added_groups)
        self.assertIn("b", p.iloc[1].added_groups)
        self.assertGreater(p.iloc[1].evaluation_cumulative_gain, 0.2)
        self.assertEqual(len(r.tables["saturation_scope"]), 900)

    def test_duplicate_zero(self):
        z = self.frame[["n1", "n2"]].rename(columns={"n1": "x", "n2": "z"})
        r = self.audit(candidate_features=z, candidate_groups={"copy": ["x", "z"]})
        self.assertEqual(len(r.tables["saturation_path"]), 1)
        self.assertAlmostEqual(r.tables["saturation_frontier"].discovery_gain.iloc[0], 0)

    def test_eval_labels_do_not_choose_path(self):
        kwargs = {"candidate_features": self.cand, "candidate_groups": {"a": ["a"], "b": ["b"], "noise": ["n3"]}}
        r = self.audit(**kwargs)
        altered = self.frame.copy()
        altered.loc[600:, "y"] = 1 - altered.loc[600:, "y"]
        q = self.audit(altered, **kwargs)
        self.assertEqual(
            r.tables["saturation_path"].added_groups.tolist(), q.tables["saturation_path"].added_groups.tolist()
        )
        np.testing.assert_allclose(
            r.tables["saturation_path"].discovery_loss, q.tables["saturation_path"].discovery_loss
        )

    def test_no_unsafe_candidates(self):
        r = self.audit(
            candidate_features=self.cand,
            candidate_availability={"a": {"post_outcome": True}},
            candidate_groups={"only": ["a"]},
        )
        self.assertNotIn("saturation_path", r.tables)
        self.assertTrue(any(f.code == "saturation" and f.status == "unsupported" for f in r.findings))

    def test_unsupervised_noise(self):
        r = audit(self.frame.drop(columns="y"), stress_noise=True, split=self.split)
        t = r.tables["noise_stress"]
        self.assertEqual(t.noise_dimensions.tolist(), [0, 16, 64, 128, 256])
        self.assertAlmostEqual(t.neighbor_recall.iloc[0], 1)
        self.assertTrue(t.target_pair_loss.isna().all())

    def test_stress_does_not_change_original_metrics(self):
        a = self.audit()
        b = self.audit(stress_noise=True)
        np.testing.assert_allclose(a.tables["local_contrasts"].pair_loss, b.tables["local_contrasts"].pair_loss)
        self.assertGreater(
            b.tables["noise_stress"].neighbor_recall.iloc[0], b.tables["noise_stress"].neighbor_recall.iloc[-1]
        )

    def test_budget_validation(self):
        with self.assertRaises(ValueError):
            Budget(saturation_reference=1)
        with self.assertRaises(ValueError):
            self.audit(stress_noise="yes")

    def test_disjoint_groups(self):
        r = self.audit(candidate_features=self.cand, candidate_groups={"a": ["a"], "ab": ["a", "b"], "b": ["b"]})
        f = next(f for f in r.findings if f.code == "saturation")
        used = set()
        groups = {"a": ["a"], "ab": ["a", "b"], "b": ["b"]}
        for k in f.metrics["selected_groups"]:
            self.assertFalse(used.intersection(groups[k]))
            used.update(groups[k])

    def test_automatic_observed_ablation(self):
        d = self.frame.copy()
        d["copy_n1"] = d.n1
        q = self.audit(d)
        t = q.tables["ablation_members"]
        groups = [set(g.feature) for _, g in t.groupby("block")]
        self.assertIn({"n1", "copy_n1"}, groups)
        self.assertTrue(q.tables["observed_ablation"].evaluation_delta_loss.notna().all())

    def test_unsupervised_ablation(self):
        r = audit(self.frame.drop(columns="y"), split=self.split)
        t = r.tables["observed_ablation"]
        self.assertTrue(t.evaluation_delta_loss.isna().all())
        self.assertTrue(t.evaluation_neighbor_recall.notna().all())
