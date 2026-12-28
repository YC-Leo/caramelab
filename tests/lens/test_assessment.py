import unittest
import tempfile
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from caramelab.lens import audit, Split, Report
from caramelab.lens.assessment import eid


class TestAssessment(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(91)
        n = 450
        self.df = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n), "y": rng.integers(0, 2, n)})
        self.split = Split("iid", np.arange(150), np.arange(150, 300), np.arange(300, n))

    def run_audit(self, d=None, **kwargs):
        return audit(self.df if d is None else d, target="y", task="classification", split=self.split, **kwargs)

    def test_post_outcome_blocker(self):
        r = self.run_audit(availability={"x": {"post_outcome": True}})
        a = r.assess()
        self.assertEqual(a["state"], "combined_diagnostics_blocked")
        self.assertEqual(a["issues"][0]["id"], "provenance_block")
        self.assertIn("1 column(s) declared post-outcome", a["issues"][0]["observation"])
        self.assertNotIn("joint_information", [x["id"] for x in a["issues"]])

    def test_strict_unknown_not_measured_leakage(self):
        a = self.run_audit(require_availability=True).assess()
        self.assertEqual(a["issues"][0]["priority"], "blocker")
        self.assertEqual(a["issues"][0]["evidence_grade"], "unavailable")
        self.assertNotIn("late entries", a["issues"][0]["observation"])

    def test_unknown_non_strict_is_limitation(self):
        a = self.run_audit().assess()
        i = next(i for i in a["issues"] if i["id"] == "provenance_unknown")
        self.assertEqual(i["priority"], "limitation")
        self.assertEqual(i["evidence_grade"], "unavailable")

    def test_missingness_priority_and_links(self):
        d = self.df.copy()
        d.loc[:110, ["x", "z"]] = np.nan
        a = self.run_audit(d).assess()
        i = next(i for i in a["issues"] if i["id"] == "missing_coverage")
        self.assertEqual(i["priority"], "review_first")
        self.assertIn("222 missing/nonfinite feature entries", i["observation"])
        self.assertIn("coverage", i["observation"])
        self.assertGreater(len(i["evidence_ids"]), 1)

    def test_unsupervised_no_target_claims(self):
        a = audit(self.df.drop(columns="y"), split=self.split, stress_noise=True).assess()
        self.assertFalse(a["target_supplied"])
        self.assertFalse(
            set(["label_review", "joint_information", "candidate_path", "unexplained_structure"])
            & {i["id"] for i in a["issues"]}
        )
        self.assertIn("noise_sensitivity", [i["id"] for i in a["issues"]])

    def test_candidate_aggregate_hides_harm(self):
        r = Report("test", {"target": "y"})
        r.add(
            "candidate_information",
            "saturation",
            "descriptive",
            "review",
            "path",
            {},
            "saturation_path",
            "saturation_curve",
        )
        r.add(
            "candidate_information",
            "saturation_context",
            "descriptive",
            "review",
            "context",
            {},
            "saturation_context",
            "saturation_context",
        )
        r.table(
            "saturation_path",
            pd.DataFrame(
                {
                    "evaluation_loss": [0.6, 0.3],
                    "groups_total": [0, 1],
                    "discovery_cumulative_gain": [0, 0.2],
                    "evaluation_cumulative_gain": [0, 0.3],
                    "evaluation_incremental_gain": [0, 0.3],
                }
            ),
        )
        r.table(
            "saturation_context",
            pd.DataFrame({"evaluation_baseline_loss": [0.2, 0.8], "evaluation_final_loss": [0.3, 0.4]}),
        )
        a = r.assess()
        x = next(x for x in a["issues"] if x["id"] == "candidate_path")
        self.assertEqual(x["priority"], "review_first")
        self.assertIn("worsened: 1", x["observation"])
        self.assertEqual(x["primary_evidence_id"], "e002")

    def test_interaction_direction_and_unavailable(self):
        for ev, expected in [
            (0.04, "cross_partition"),
            (-0.02, "descriptive"),
            (0.001, "descriptive"),
            (None, "unavailable"),
        ]:
            r = Report("test", {"target": "y"})
            r.add(
                "information",
                "nonlinear_joint",
                "descriptive",
                "review",
                "pair",
                {
                    "selected_discovery_excess": 0.1,
                    "selected_evaluation_excess": ev,
                    "screened_pairs": 5,
                    "possible_pairs": 5,
                },
            )
            x = r.assess()["issues"][0]
            self.assertEqual(x["evidence_grade"], expected)

    def test_context_direction_not_assumed(self):
        r = Report("test", {"target": "y"})
        r.add("sufficiency", "unresolved_contrasts", "descriptive", "review", "loss", {"pair_loss": 0.2})
        r.add("sufficiency", "contrast_structure", "descriptive", "review", "context", {"selected_context": "x"})
        r.add(
            "sufficiency",
            "contrast_context_profile",
            "descriptive",
            "info",
            "profile",
            {},
            "contrast_context_profile",
            "contrast_profile",
        )
        r.table(
            "contrast_context_profile",
            pd.DataFrame({"bin": ["a", "b"], "discovery_mean": [0.1, 0.3], "evaluation_mean": [0.4, 0.2]}),
        )
        x = next(x for x in r.assess()["issues"] if x["id"] == "unexplained_structure")
        self.assertEqual(x["evidence_grade"], "descriptive")
        self.assertIn("did not persist", x["observation"])

    def test_determinism_ids_and_bundle(self):
        r = self.run_audit()
        a = r.assess()
        self.assertEqual(a, r.assess())
        ids = {eid(i) for i in range(len(r.findings))}
        self.assertTrue(all(set(x["evidence_ids"]) <= ids for x in a["issues"]))
        self.assertLessEqual(len(a["featured_evidence_ids"]), 3)
        with tempfile.TemporaryDirectory() as tmp:
            p = r.to_bundle(tmp)
            ev = json.loads((p / "evidence.json").read_text())
            asmt = json.loads((p / "assessment.json").read_text())
            self.assertEqual(ev["assessment"], asmt)
            self.assertEqual(set(f["evidence_id"] for f in ev["findings"]), ids)
            h = (p / "report.html").read_text()
            self.assertTrue(all(f'id="{i}"' in h for i in ids))
            self.assertEqual(set(re.findall(r'href="#(e\d+)"', h)) - ids, set())
            self.assertTrue((p / "review_plan.csv").is_file())

    def test_escaped_html_and_plot_failure(self):
        r = Report("<img src=x onerror=alert(1)>", {"target": None, "rows": 5, "features": 1, "task": "unsupervised"})
        r.add("test", "custom", "descriptive", "info", "<script>alert(1)</script>", {}, "raw", "not_a_plot")
        r.table("raw", pd.DataFrame({"a": ["<script>alert(2)</script>"]}))
        with tempfile.TemporaryDirectory() as tmp:
            h = r.to_html(Path(tmp) / "report.html").read_text()
            self.assertNotIn("<script>alert(1)</script>", h)
            self.assertIn("&lt;script&gt;alert(1)", h)
            self.assertIn("Chart unavailable: ValueError", h)

    def test_full_view_and_invalid_view(self):
        r = self.run_audit()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "report.html"
            full = r.to_html(p, view="full").read_text()
            self.assertEqual(len(re.findall(r'<details id="e\d+" class="evidence.*?" open>', full)), len(r.findings))
            with self.assertRaises(ValueError):
                r.to_html(p, view="nonsense")

    def test_inconclusive_is_not_pass(self):
        d = self.df.copy()
        d["x"] = 1.0
        d["z"] = 1.0
        r = self.run_audit(d)
        a = r.assess()
        self.assertEqual(a["state"], "geometry_unavailable")
        self.assertTrue(any(x["id"] == "unsupported_checks" for x in a["issues"]))
