"""Tiny interface/lifecycle checks, not generation, inference or training."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_dynamic_context as runner
from dynamic_numeric import canonical_period_masses, PERIOD_MASS_TOLERANCE


class DynamicContextTests(unittest.TestCase):
    def test_plan_is_read_only_and_contains_all_fits(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp).resolve() / "uncreated"
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                runner.main(["plan", "--run-dir", str(run)])
            plan = json.loads(output.getvalue())
            self.assertEqual(len(plan["units"]["train"]), 40)
            self.assertEqual(len(plan["units"]["baselines"]), 8)
            self.assertEqual(plan["trained_horizons"], list(range(1, 9)))
            self.assertFalse(plan["old_Drive_archives_required"])
            self.assertFalse(plan["science_executed"])
            self.assertFalse(run.exists())

    def test_execution_requires_explicit_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp).resolve() / "uncreated"
            with self.assertRaisesRegex(RuntimeError, "require --execute"):
                runner.main(["assets", "--run-dir", str(run)])
            self.assertFalse(run.exists())

    def test_barrier_rejects_missing_fits_before_test_generation(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "Missing completed unit"):
                runner.all_fit_barrier(Path(tmp), runner.specification())
            self.assertFalse(list(Path(tmp).rglob("*.npz")))

    def test_completion_manifest_detects_payload_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            runner.atomic_json(run / "RUN.json", {"identity": {"fixture": True}})
            identity = {"run": runner.canonical_hash({"fixture": True}), "phase": "preflight",
                        "unit": "all", "dependencies": {}}
            folder = run / "results/preflight/all/attempts/tiny_fixture"
            runner.atomic_json(folder / "payload/REPORT.json", {"fixture": "not a scientific fit"})
            runner.atomic_json(folder / "COMPLETE.json", {"identity": identity,
                               "files": runner.inventory(folder / "payload")})
            runner.atomic_json(runner.pointer(run, "preflight", "all"),
                               {"identity": identity, "attempt": "tiny_fixture",
                                "complete_sha256": runner.digest(folder / "COMPLETE.json")})
            self.assertEqual(runner.verified(run, "preflight", "all"), folder / "payload")
            args = SimpleNamespace(run_dir=run, retry_failed=False, old_runtime_stopped=False)
            with mock.patch.object(runner.subprocess, "Popen", side_effect=AssertionError("must skip")):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    runner.execute_unit(args, runner.specification(), "preflight", "all")
            self.assertIn("verified_complete_skip", output.getvalue())
            (folder / "payload/extra.txt").write_text("unexpected fixture file")
            with self.assertRaisesRegex(RuntimeError, "Completed payload changed"):
                runner.verified(run, "preflight", "all")

    def test_roundoff_repair_preserves_support_and_input(self):
        eps = np.finfo(np.float64).eps
        original = np.array([[1 + eps, 0.], [1., 1e-100], [.3, .7]])
        before = original.copy()
        repaired, report = canonical_period_masses(original, return_report=True)
        np.testing.assert_array_equal(original, before)
        np.testing.assert_array_equal(repaired.sum(axis=1), np.ones(3))
        np.testing.assert_array_equal(repaired > 0, original > 0)
        np.testing.assert_array_equal(canonical_period_masses(repaired), repaired)
        self.assertTrue(report["zero_support_preserved"])
        with self.assertRaises(ValueError):
            canonical_period_masses([[1 + 2 * PERIOD_MASS_TOLERANCE, 0.]])
        with self.assertRaises(ValueError):
            canonical_period_masses([[-eps, 1.]])

    def test_fixed_design_not_an_extrapolation_experiment(self):
        spec = runner.specification()
        self.assertEqual(spec["expected_neural_fits"], 40)
        self.assertEqual(spec["total_neural_updates"], 20480)
        self.assertEqual(spec["primary_horizons"], [5, 6, 7, 8])
        self.assertFalse(spec["tgn"]["learned_extrapolation_claim"])
        self.assertIn("fitted_HMM_m2", spec["tgn"]["metadata"])
        self.assertIn("fitted_hmm", spec["baselines"])


if __name__ == "__main__":
    unittest.main()
