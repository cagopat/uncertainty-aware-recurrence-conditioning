"""Portable orchestration contracts only: no data generation, fit or inference."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_architecture_comparison as runner


class ArchitectureComparisonTests(unittest.TestCase):
    def setUp(self):
        self.spec = runner.read(ROOT / "configs/architecture_comparison.json")

    def test_declared_counts_and_unchanged_budget(self):
        self.assertEqual(len(runner.units("calibrate", self.spec)), 18)
        self.assertEqual(len(runner.units("tune", self.spec)), 48)
        self.assertEqual(len(runner.units("train", self.spec)), 128)
        self.assertEqual(len(runner.units("evaluate", self.spec)), 128)
        self.assertEqual(self.spec["epochs"] * self.spec["updates_per_epoch"], 1024)
        self.assertEqual(self.spec["arms"], ["raw", "hard", "equal", "fitted_soft"])
        self.assertEqual(self.spec["learning_rates"], [.0003, .001, .003])
        self.assertEqual(self.spec["training_horizons"], [1, 2, 3, 4])
        self.assertEqual(self.spec["primary_horizons"], [5, 6, 7, 8])
        self.assertEqual(self.spec, runner.read(runner.CODE / "SPEC.json"))

    def test_every_test_block_requires_every_main_fit(self):
        expected = {("train", name) for name in runner.units("train", self.spec)}
        for block in self.spec["blocks"]:
            actual = set(runner.dependencies("test", block, self.spec))
            self.assertTrue(expected.issubset(actual))
            self.assertIn(("calibrate", block), actual)
        self.assertEqual(len(runner.dependencies("select", "all", self.spec)), 48)
        self.assertEqual(len(runner.dependencies("tables", "all", self.spec)), 128)

    def test_plan_and_status_do_not_import_scientific_libraries(self):
        for phase in ("plan", "status"):
            code = ("import sys; sys.path.insert(0, 'scripts'); "
                    "import run_architecture_comparison as r; "
                    "sys.argv=['runner', '" + phase + "', '--run', sys.argv[1]]; r.main(); "
                    "assert not any(n in sys.modules for n in ['numpy','scipy','torch','pandas'])")
            with tempfile.TemporaryDirectory() as folder:
                target = Path(folder) / "absent"
                result = subprocess.run([sys.executable, "-c", code, str(target)], cwd=ROOT,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertFalse(target.exists())

    def test_execute_opt_in_before_any_mutation(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "not-created"
            result = subprocess.run([sys.executable, str(ROOT / "scripts/run_architecture_comparison.py"),
                                     "all", "--run", str(target)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Add --execute", result.stderr)
            self.assertFalse(target.exists())

    def test_evaluation_uses_original_checkpoint_name(self):
        fit = "B00__tgn__fitted_soft"
        inputs = {(p, n): Path("/example") / p / n
                  for p, n in runner.dependencies("evaluate", fit, self.spec)}
        args = runner.worker_arguments("evaluate", fit, Path("/output"), inputs, self.spec)
        self.assertEqual(args[args.index("--checkpoint") + 1], "/example/train/" + fit + "/model.pt")
        self.assertEqual(args[args.index("--phase") + 1], "evaluate")

    def test_tuning_uses_prespecified_rate(self):
        fit = "D00__graphmixer__equal__lr2"
        args = runner.worker_arguments("tune", fit, Path("/output"),
                                       {("assets", "D00"): Path("/assets")}, self.spec)
        self.assertEqual(args[args.index("--lr") + 1], "0.003")
        self.assertEqual(args[args.index("--phase") + 1], "train")

    def _epoch(self, attempt, epoch, fit="B00__tgn__raw", content="dummy checkpoint"):
        folder = attempt / "payload" / "epochs" / f"epoch_{epoch:03d}"
        folder.mkdir(parents=True)
        (folder / "CHECKPOINT.pt").write_text(content)
        (folder / "TRAINING.json").write_text(json.dumps({"epochs": [{"epoch": n} for n in range(1, epoch + 1)]}))
        runner.atomic_json(folder / "COMPLETE.json", {
            "identity": {"fit": fit, "spec_sha256": runner.canonical_hash(self.spec)}, "epoch": epoch,
            "files": {name: runner.digest(folder / name) for name in ("CHECKPOINT.pt", "TRAINING.json")}})
        return folder

    def test_resume_is_contiguous_and_hash_verified(self):
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "first", Path(folder) / "second"
            self._epoch(first, 1)
            self._epoch(second, 1)
            last = self._epoch(second, 2)
            self.assertEqual(runner.resumable_epochs([first, second], "B00__tgn__raw"), second / "payload")
            (last / "CHECKPOINT.pt").write_text("changed")
            with self.assertRaisesRegex(RuntimeError, "checksum"):
                runner.resumable_epochs([first, second], "B00__tgn__raw")

    def test_resume_rejects_gap_and_conflict(self):
        with tempfile.TemporaryDirectory() as folder:
            attempt = Path(folder) / "gap"
            self._epoch(attempt, 2)
            with self.assertRaisesRegex(RuntimeError, "Noncontiguous"):
                runner.resumable_epochs([attempt], "B00__tgn__raw")
        with tempfile.TemporaryDirectory() as folder:
            first, second = Path(folder) / "first", Path(folder) / "second"
            self._epoch(first, 1)
            self._epoch(second, 1, content="different but internally hashed")
            with self.assertRaisesRegex(RuntimeError, "Conflicting"):
                runner.resumable_epochs([first, second], "B00__tgn__raw")

    def test_completed_units_are_verified_without_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            identity = {"fixture": True}
            runner.atomic_json(run / "RUN.json", {"identity": identity})
            root = run / "units/preflight/all"
            payload = root / "attempts/fixture/payload"
            runner.atomic_json(payload / "REPORT.json", {"fixture_only": True})
            runner.atomic_json(root / "COMPLETE.json", {
                "identity": {"run": runner.canonical_hash(identity), "phase": "preflight", "unit": "all"},
                "payload": "attempts/fixture/payload", "files": runner.inventory(payload), "inputs": {}})
            with patch.object(runner.subprocess, "Popen", side_effect=AssertionError("must not execute")):
                runner.execute_unit(run, "preflight", "all", self.spec, False, {})
            (payload / "REPORT.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "payload changed"):
                runner.verified(run, "preflight", "all", {})

    def test_training_group_gate_checks_budget_pairing_and_schedules(self):
        with tempfile.TemporaryDirectory() as folder:
            names = ["B00__tgn__raw", "B00__tgn__hard", "B00__graphmixer__raw"]
            paths = {name: Path(folder) / name for name in names}
            reports = {}
            for name, path in paths.items():
                host = name.split("__")[1]
                reports[name] = {"fit": name, "epoch": 32, "total_updates": 1024,
                                 "initialization_sha256": host, "trainable_parameters": 10 if host == "tgn" else 12}
                runner.atomic_json(path / "REPORT.json", reports[name])
                runner.atomic_json(path / "TRAINING.json", {"epochs": [
                    {"epoch": i, "schedule_sha256": str(i)} for i in range(1, 33)]})
            runner.verify_fit_group(paths, names)
            with self.assertRaisesRegex(RuntimeError, "complete declared"):
                runner.verify_fit_group(paths, names + ["B01__tgn__raw"])
            altered = dict(reports[names[1]], initialization_sha256="different")
            (paths[names[1]] / "REPORT.json").write_text(json.dumps(altered))
            with self.assertRaisesRegex(RuntimeError, "initialization"):
                runner.verify_fit_group(paths, names)
            (paths[names[1]] / "REPORT.json").write_text(json.dumps(reports[names[1]]))
            history = runner.read(paths[names[2]] / "TRAINING.json")
            history["epochs"][-1]["schedule_sha256"] = "different"
            (paths[names[2]] / "TRAINING.json").write_text(json.dumps(history))
            with self.assertRaisesRegex(RuntimeError, "schedules"):
                runner.verify_fit_group(paths, names)


if __name__ == "__main__":
    unittest.main()
