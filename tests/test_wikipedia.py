"""Release and launcher checks only: no data, model, fit or forecast is executed."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
MODULE = importlib.util.spec_from_file_location("wikipedia_launcher", ROOT / "scripts/run_wikipedia.py")
runner = importlib.util.module_from_spec(MODULE)
MODULE.loader.exec_module(runner)


class WikipediaReleaseTests(unittest.TestCase):
    def test_locked_design(self):
        spec = runner.specification()
        self.assertEqual(spec["sampling"]["val_queries"], 1000)
        self.assertEqual(spec["sampling"]["test_queries"], 2000)
        self.assertEqual(spec["sampling"]["seed"], 20261126)
        self.assertEqual(spec["training"]["epochs"], 5)
        self.assertEqual(len(spec["hosts"]) * len(spec["arms"]) * len(spec["training"]["seeds"]), 30)
        self.assertTrue(spec["data"]["preserve_every_event"])
        self.assertTrue(spec["data"]["preserve_every_official_negative"])
        self.assertEqual(spec["baselines"]["names"], [
            "frequency", "frequency7d", "recency", "popularity", "edgebank", "edgebank7d",
            "stationary", "daily", "weekly", "soft", "hard", "equal", "history_logistic"])

    def test_plan_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "not_created"
            process = subprocess.run([sys.executable, str(ROOT / "scripts/run_wikipedia.py"),
                                      "plan", "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            plan = json.loads(process.stdout)
            self.assertEqual(plan["fits"], 30)
            self.assertFalse(plan["execution"])
            self.assertFalse(plan["continuation_supported"])
            self.assertFalse(output.exists())

    def test_status_does_not_create_output(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "not_created"
            process = subprocess.run([sys.executable, str(ROOT / "scripts/run_wikipedia.py"),
                                      "status", "--output", str(output)], capture_output=True, text=True)
            self.assertEqual(process.returncode, 0, process.stderr)
            report = json.loads(process.stdout)
            self.assertFalse(report["initialized"])
            self.assertFalse(report["status_executes_science"])
            self.assertFalse(output.exists())

    def test_explicit_execution_and_source_required(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "not_created"
            common = [sys.executable, str(ROOT / "scripts/run_wikipedia.py"), "prepare", "--output", str(output)]
            no_execution = subprocess.run(common, capture_output=True, text=True)
            self.assertNotEqual(no_execution.returncode, 0)
            self.assertIn("Nothing ran", no_execution.stderr)
            no_source = subprocess.run(common + ["--execute"], capture_output=True, text=True)
            self.assertNotEqual(no_source.returncode, 0)
            self.assertIn("nothing is downloaded", no_source.stderr)
            self.assertFalse(output.exists())

    def test_caps_fail_closed(self):
        runner.validate_budget(12, 20)
        for limits in ((12.01, 20), (12, 22), (0, 20), (12, float("nan")), (float("inf"), 20)):
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                runner.validate_budget(*limits)

    def test_output_cannot_write_into_source(self):
        for path in (ROOT, ROOT.parent, ROOT / "configs/run", ROOT / "experiments/run", ROOT / "runs"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                runner.validate_output(path)
        self.assertEqual(runner.validate_output(ROOT / "runs/wikipedia"), ROOT / "runs/wikipedia")

    def test_session_flags_require_explicit_recovery(self):
        args = SimpleNamespace(output=Path("run"), retry_failed=False, old_runtime_stopped=False)
        with patch.object(runner, "command") as command:
            runner.session_command(args, "train", Path("package"))
        argv = command.call_args.args[0]
        self.assertIn("--execute", argv)
        self.assertNotIn("--retry-failed", argv)
        self.assertNotIn("--old-runtime-stopped", argv)
        args.retry_failed = True
        args.old_runtime_stopped = True
        with patch.object(runner, "command") as command:
            runner.session_command(args, "train", Path("package"))
        argv = command.call_args.args[0]
        self.assertIn("--retry-failed", argv)
        self.assertIn("--old-runtime-stopped", argv)

    def test_package_is_an_exact_local_copy(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            staged = runner.stage_package(output)
            manifest = runner.read(staged / "PACKAGE_MANIFEST.json")
            self.assertEqual(runner.digest(staged / "SPEC.json"), runner.digest(runner.CONFIG))
            for name, digest in manifest["files"].items():
                self.assertEqual(runner.digest(staged / name), digest)
            self.assertEqual(staged, runner.stage_package(output))
            self.assertFalse((output / "study").exists())
            self.assertFalse((output / "work").exists())

    def test_changed_staged_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            staged = runner.stage_package(output)
            (staged / "SPEC.json").write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "Staged source changed"):
                runner.stage_package(output)

    def test_report_pointer_is_hash_bound(self):
        with tempfile.TemporaryDirectory() as folder:
            remote = Path(folder)
            root = remote / "results/audit/all"
            attempt = root / "attempts/example"
            report = attempt / "payload/REPORT.json"
            runner.immutable_json(report, {"example": True})
            runner.immutable_json(attempt / "COMPLETE.json", {"phase": "audit", "unit": "all",
                                  "files": {"REPORT.json": runner.digest(report)}})
            runner.immutable_json(root / "RESULT.json", {"phase": "audit", "unit": "all", "attempt": "attempts/example",
                                  "complete_sha256": runner.digest(attempt / "COMPLETE.json")})
            self.assertEqual(runner.completed_report(remote, "audit"), report)
            report.write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "Completed report changed"):
                runner.completed_report(remote, "audit")

    def test_all_modules_parse_without_importing_them(self):
        files = list((ROOT / "experiments/wikipedia").rglob("*.py"))
        self.assertGreater(len(files), 30)
        for path in files:
            with self.subTest(path=path.relative_to(ROOT)):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_scientific_guards_are_preserved(self):
        session = (ROOT / "experiments/wikipedia/wiki_session.py").read_text()
        self.assertIn("uncached_direct_in_training_and_evaluation", session)
        self.assertIn("def require_full_parity", session)
        self.assertIn("verify_selection(args.remote, spec)", session)
        self.assertIn("hours <= args.max_gpu_hours and gib <= args.max_artifact_gib", session)
        launcher = (ROOT / "scripts/run_wikipedia.py").read_text()
        tree = ast.parse(launcher)
        imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertNotIn("torch", imported)
        self.assertNotIn("numpy", imported)
        self.assertNotIn("download", runner.STAGES)
        self.assertNotIn("import args", launcher)


if __name__ == "__main__":
    unittest.main()
