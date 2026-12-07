#!/usr/bin/env python3
"""Portable entry point for the bounded Wikipedia comparison (notebook 75).

Plan and status use only the standard library. No command installs packages or
downloads data. Scientific and engineering workers are the archived study code.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments" / "wikipedia"
CONFIG = ROOT / "configs" / "wikipedia.json"
STAGES = ("plan", "status", "check-env", "prepare", "engineering", "run")


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def immutable_json(path, value):
    path = Path(path)
    payload = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    require(not path.is_symlink(), "Linked output is not supported: " + str(path))
    if path.exists():
        require(path.read_bytes() == payload, "Existing run identity changed: " + str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        handle.write(payload)


def specification():
    spec = read(CONFIG)
    require(spec == read(SOURCE / "SPEC.json"), "Public configuration and scientific package disagree")
    require(spec["hosts"] == ["tgn", "graphmixer"], "Unexpected host set")
    require(spec["arms"] == ["native", "raw", "hard", "equal", "soft"], "Unexpected arm set")
    require(spec["training"]["seeds"] == [1101, 1102, 1103], "Unexpected paired seeds")
    require(spec["training"]["epochs"] == 5, "This runner supports the five-epoch protocol only")
    require(spec["sampling"]["val_queries"] == 1000 and
            spec["sampling"]["test_queries"] == 2000, "The fixed query sample changed")
    require(spec["cost"]["max_gpu_hours"] == 12 and spec["cost"]["max_artifact_gib"] == 20,
            "The bounded study has a 12-hour/20-GiB ceiling")
    return spec


def validate_budget(hours, gib):
    require(math.isfinite(hours) and math.isfinite(gib) and 0 < hours <= 12 and 0 < gib <= 20,
            "Use positive caps no greater than 12 worker-hours and 20 GiB; this runner does not bypass the cost gate")


def validate_output(path):
    require(not path.is_symlink(), "Use a regular output directory")
    output = path.resolve()
    require(output != ROOT and output not in ROOT.parents,
            "Run output must not be the repository or one of its parent directories")
    if ROOT in output.parents:
        require(ROOT / "runs" in output.parents,
                "Inside the repository, keep each run under runs/<name>")
    return output


def plan(output):
    spec = specification()
    return {
        "study": "Bounded Wikipedia TGN–GraphMixer comparison",
        "configuration_sha256": digest(CONFIG),
        "hosts": spec["hosts"], "arms": spec["arms"],
        "seeds": spec["training"]["seeds"], "fits": 30,
        "maximum_epochs": 5, "early_stopping_patience": 3,
        "validation_queries": 1000, "test_queries": 2000,
        "query_sample_seed": 20261126,
        "history": "Every event is retained; only scored validation/test queries are sampled",
        "candidates": "Complete released candidate list for each sampled query",
        "baselines": spec["baselines"]["names"],
        "fixed_average": "Within-host, within-seed average of hard and soft sigmoid scores",
        "output": str(output), "execution": False,
        "stages": ["prepare", "engineering", "run"],
        "caps": {"cumulative_worker_hours": 12, "artifact_gib": 20},
        "scope": "Sampled-query development comparison; not a TGB leaderboard submission",
        "continuation_supported": False,
    }


def package_files():
    files = {}
    for path in sorted(SOURCE.rglob("*")):
        require(not path.is_symlink(), "Linked implementation file: " + str(path))
        if path.is_file() and "__pycache__" not in path.parts and path.suffix not in (".pyc", ".pyo"):
            files[path.relative_to(SOURCE).as_posix()] = path
    require(files and "wiki_session.py" in files, "Wikipedia implementation is missing")
    files["SPEC.json"] = CONFIG
    return files


def stage_package(output):
    """Copy immutable release bytes; never modify the scientific implementation."""
    package = output / "package"
    files = package_files()
    manifest = {"files": {name: digest(path) for name, path in files.items()},
                "scope": "Portable notebook-75 package; original scientific modules, no notebook UI"}
    # Check identity before copying anything into an existing run.
    if (package / "PACKAGE_MANIFEST.json").exists():
        require(read(package / "PACKAGE_MANIFEST.json") == manifest,
                "This run was staged from different source bytes; use a separate output directory")
    for name, original in files.items():
        target = package / name
        require(not target.is_symlink(), "Linked staged implementation: " + str(target))
        if target.exists():
            require(digest(target) == manifest["files"][name], "Staged source changed: " + name)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with original.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
    immutable_json(package / "PACKAGE_MANIFEST.json", manifest)
    immutable_json(output / "PORTABLE_RUN.json", {
        "runner_sha256": digest(Path(__file__)),
        "configuration_sha256": digest(CONFIG),
        "package_manifest_sha256": digest(package / "PACKAGE_MANIFEST.json"),
        "scientific_source_changes": False,
        "authorization": "Explicit --execute; no interactive review claims or automatic downloads",
        "supported_protocol": "Notebook 75, maximum five epochs, sampled-query development evaluation",
    })
    return package


def completed_report(remote, phase):
    """Resolve a receipt-bound report without importing scientific code."""
    root = remote / "results" / phase / "all"
    pointer = read(root / "RESULT.json")
    require(pointer.get("phase") == phase and pointer.get("unit") == "all", "Report pointer identity changed")
    relative = Path(pointer["attempt"])
    require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe attempt pointer")
    attempt = root / relative
    require(digest(attempt / "COMPLETE.json") == pointer["complete_sha256"], "Completion receipt changed")
    receipt = read(attempt / "COMPLETE.json")
    require(receipt.get("phase") == phase and receipt.get("unit") == "all", "Completion unit identity changed")
    report = attempt / "payload" / "REPORT.json"
    require(digest(report) == receipt["files"]["REPORT.json"], "Completed report changed")
    return report


def command(arguments, output, label):
    folder = output / "logs"
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / (label + "_" + uuid.uuid4().hex[:12] + ".log")
    with log.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps({"argv": [str(value) for value in arguments]}) + "\n")
        handle.flush()
        process = subprocess.Popen([str(value) for value in arguments], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            result = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    require(result == 0, f"{label} stopped; inspect {log}. Existing evidence is preserved")


def session_command(args, phase, package, extra=()):
    command_line = [sys.executable, package / "wiki_session.py", phase,
                    "--package", package, "--remote", args.output / "study",
                    "--work", args.output / "work"]
    if phase != "status":
        command_line.append("--execute")
    if args.retry_failed:
        command_line.append("--retry-failed")
    if args.old_runtime_stopped:
        command_line.append("--old-runtime-stopped")
    command(command_line + list(extra), args.output, phase)


def check_environment():
    """Probe the real import path, not the unrelated legacy args module."""
    probe = """
import importlib.metadata as metadata
import json, platform, sys
sys.path.insert(0, sys.argv[1])
from wiki_data import official_imports
official_imports()
import numpy, scipy, pandas, sklearn, torch, torch_geometric
assert torch_geometric.__version__ == '2.7.0', 'This protocol requires PyG 2.7.0'
print(json.dumps({'python': platform.python_version(),
    'versions': {name: metadata.version(name) for name in
        ('numpy', 'scipy', 'pandas', 'scikit-learn', 'torch', 'torch-geometric', 'clint', 'args', 'requests', 'tqdm')},
    'cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'models_executed': False}, indent=2))
"""
    subprocess.run([sys.executable, "-c", probe, str(SOURCE)], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "wikipedia")
    parser.add_argument("--source", type=Path, help="Exact, already downloaded tgbl-wiki-v2 ZIP")
    parser.add_argument("--execute", action="store_true", help="Authorize the requested preparation, engineering or scientific stage")
    parser.add_argument("--max-hours", type=float, default=12)
    parser.add_argument("--max-gib", type=float, default=20)
    parser.add_argument("--retry-failed", action="store_true", help="Retry an inspected incomplete unit, keeping its previous evidence")
    parser.add_argument("--old-runtime-stopped", action="store_true", help="Recover a stale writer lock only after its process has stopped")
    args = parser.parse_args(argv)
    args.output = validate_output(args.output)
    specification()
    if args.stage == "plan":
        print(json.dumps(plan(args.output), indent=2))
        return
    if args.stage == "check-env":
        check_environment()
        return
    if args.stage == "status":
        # The archived status function is stdlib-only and authenticates receipts.
        subprocess.run([sys.executable, SOURCE / "wiki_session.py", "status",
                        "--package", SOURCE, "--remote", args.output / "study",
                        "--work", args.output / "work"], check=True)
        return
    require(args.execute, "Nothing ran. Add --execute to authorize this stage; plan/status need no flag")
    validate_budget(args.max_hours, args.max_gib)
    if args.stage == "prepare":
        require(args.source is not None and args.source.is_file() and not args.source.is_symlink(),
                "Supply --source with the exact existing tgbl-wiki-v2 ZIP; nothing is downloaded automatically")
    # Authenticate the distributed release before it becomes an immutable run.
    subprocess.run([sys.executable, ROOT / "scripts/check_repository.py"], check=True)
    package = stage_package(args.output)
    remote = args.output / "study"
    if args.stage == "prepare":
        session_command(args, "initialize", package)
        session_command(args, "audit", package, ["--source", args.source.resolve()])
        session_command(args, "sampling", package)
        print("Audit and fixed query sample saved. Inspect their reports before engineering.")
    elif args.stage == "engineering":
        extra = ["--approve", "--audit-hash", digest(completed_report(remote, "audit"))]
        session_command(args, "preflight", package, extra)
        session_command(args, "scaling", package, extra)
        print("Parity and cost reports saved. The run stage will enforce the measured cost gate.")
    else:
        extra = ["--approve", "--approve-retention", "--plan-hash", digest(remote / "PLAN.json"),
                 "--max-gpu-hours", args.max_hours, "--max-artifact-gib", args.max_gib]
        for phase in ("audit", "sampling", "preflight", "scaling"):
            extra += ["--" + phase + "-hash", digest(completed_report(remote, phase))]
        session_command(args, "freeze", package, extra)
        for phase in ("baselines", "train", "seal-selection", "test", "analyze"):
            session_command(args, phase, package)
        report = completed_report(remote, "analysis")
        print("Results:", report.parent / "RESULTS.md")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
