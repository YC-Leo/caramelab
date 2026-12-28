import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from caramelab.lens import audit, Split, Budget
from caramelab.lens.geometry import encode
from caramelab.lens.splitting import choose_split
from caramelab.lens.__main__ import main


class TestHardening(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(113)
        self.df = pd.DataFrame({"x": rng.normal(size=240), "y": rng.normal(size=240)})
        self.split = Split("iid", np.arange(120), np.arange(120, 180), np.arange(180, 240))

    def find(self, r, code):
        return next(f for f in r.findings if f.code == code)

    def audit(self, d, **kw):
        return audit(d, target="y", task="regression", split=self.split, **kw)

    def test_missing_supervised(self):
        d = self.df.copy()
        d.x = np.nan
        r = self.audit(d)
        self.assertEqual(self.find(r, "relationship_shift").status, "inconclusive")
        self.assertEqual(self.find(r, "geometry_unavailable").status, "unsupported")

    def test_constant_supervised(self):
        d = self.df.copy()
        d.x = 1
        r = self.audit(d)
        self.assertEqual(self.find(r, "relationship_shift").status, "inconclusive")

    def test_tiny(self):
        r = audit(self.df.iloc[:12], target="y", task="regression")
        self.assertEqual(self.find(r, "marginal_association").status, "inconclusive")

    def test_wrong_input(self):
        for d in [None, [1, 2, 3], np.ones((3, 3))]:
            with self.assertRaises(ValueError):
                audit(d)

    def test_invalid_budget(self):
        for v in [True, 0.5, -1]:
            with self.assertRaises(ValueError):
                Budget(batch=v)

    def test_timestamp_numeric(self):
        d = self.df.assign(time=np.arange(240))
        with self.assertRaises(ValueError):
            audit(d, target="y", task="regression", roles={"time": "time"})

    def test_mixed_type(self):
        d = self.df.assign(x=pd.Series([1, "1"] * 120, dtype=object))
        with self.assertRaises(ValueError):
            self.audit(d)

    def test_complex(self):
        d = self.df.assign(x=1 + 2j)
        with self.assertRaises(ValueError):
            self.audit(d)

    def test_large_int(self):
        d = self.df.assign(x=np.arange(240, dtype="int64") + 2**53)
        with self.assertRaises(ValueError):
            self.audit(d)

    def test_constant_reference_change(self):
        d = pd.DataFrame({"x": [1.0, 1.0, 2.0], "z": [0.0, 1.0, 2.0]})
        _, v, _, _ = encode(d, ["x", "z"], np.array([0, 1]), Budget())
        self.assertFalse(v[-1])

    def test_memory_cap(self):
        d = pd.DataFrame(np.random.default_rng(42).normal(size=(3000, 30)))
        d.columns = [str(i) for i in d]
        r = audit(d, budget=Budget(max_working_mb=1))
        self.assertIn("budget", self.find(r, "geometry_unavailable").summary)
        self.assertIn("feature_profile", r.tables)

    def test_embargo(self):
        d = self.df.assign(t=pd.date_range("2020", periods=240, freq="h"))
        with self.assertRaisesRegex(ValueError, "embargo"):
            choose_split(d, Split("forward", embargo="2h"), "t", None, Budget())

    def test_group_forward(self):
        d = self.df.assign(t=pd.date_range("2020", periods=240, freq="h"), g=np.repeat([1, 2, 3], [120, 60, 60]))
        s = Split("group_forward", self.split.reference, self.split.discovery, self.split.evaluation, "1h")
        _, mode = choose_split(d, s, "t", "g", Budget())
        self.assertEqual(mode, "group_forward")
        d.loc[239, "g"] = 1
        with self.assertRaisesRegex(ValueError, "group leakage"):
            choose_split(d, s, "t", "g", Budget())

    def test_provenance_origin(self):
        d = self.df.assign(t=pd.date_range("2020", periods=240, freq="h"))
        d["origin"] = d.t - pd.Timedelta(hours=2)
        d["known"] = d.t - pd.Timedelta(hours=1)
        r = audit(
            d,
            target="y",
            task="regression",
            roles={"time": "t", "origin": "origin"},
            availability={"x": {"available_at": "known"}},
        )
        self.assertEqual(self.find(r, "availability").metrics["late_entries"], 240)
        self.assertNotIn("local_contrasts", r.tables)

    def test_declared_post_outcome_no_time(self):
        r = self.audit(self.df, availability={"x": {"post_outcome": True}})
        self.assertEqual(self.find(r, "availability").priority, "critical")

    def test_partial_provenance(self):
        r = self.audit(self.df, require_availability=True)
        self.assertEqual(self.find(r, "availability").metrics["unknown_entries"], 240)
        self.assertNotIn("local_contrasts", r.tables)

    def test_late_candidate(self):
        d = self.df.assign(t=pd.date_range("2020", periods=240, freq="h"))
        c = pd.DataFrame({"new": d.y, "known_new": d.t + pd.Timedelta(hours=1)})
        r = audit(
            d,
            target="y",
            task="regression",
            roles={"time": "t"},
            candidate_features=c,
            candidate_availability={"new": {"available_at": "known_new"}},
        )
        self.assertEqual(r.tables["candidate_evidence"].status.iloc[0], "unsupported")
        self.assertEqual(r.tables["candidate_availability"].late.iloc[0], 240)
        self.assertIn("local_contrasts", r.tables)

    def test_unseen_class(self):
        d = self.df.copy()
        d.y = np.where(np.arange(240) % 2, "a", "b")
        d.loc[239, "y"] = "unseen"
        r = audit(d, target="y", task="classification", split=self.split)
        row = r.tables["label_review"].query("row_position==239").iloc[0]
        self.assertTrue(row.unseen_reference_class)
        self.assertTrue(pd.isna(row.margin))

    def test_class_column_collision(self):
        d = self.df.copy()
        d.y = np.where(np.arange(240) % 2, "recorded", "a")
        r = audit(d, target="y", task="classification", split=self.split)
        self.assertIn("class:recorded", r.tables["label_pair_matrix"])

    def test_missing_column_collision(self):
        d = self.df.rename(columns={"x": "feature"})
        d.loc[1, "feature"] = np.nan
        r = self.audit(d)
        self.assertIn("missing:feature", r.tables["co_missingness"])

    def test_unavailable_candidate_report(self):
        r = self.audit(self.df, candidate_features=pd.DataFrame({"blank": np.nan}, index=self.df.index))
        with tempfile.TemporaryDirectory() as p:
            self.assertTrue(r.to_html(Path(p) / "report.html").exists())

    def test_cli(self):
        with tempfile.TemporaryDirectory() as p:
            f = Path(p) / "input.csv"
            self.df.to_csv(f, index=False)
            self.assertEqual(main([str(f), "--target", "y", "--task", "regression", "--out", str(Path(p) / "out")]), 0)
            self.assertTrue((Path(p) / "out/report.html").exists())


if __name__ == "__main__":
    unittest.main()
