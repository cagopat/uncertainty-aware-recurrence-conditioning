#!/usr/bin/env python3
"""Portable rerun of the matched synthetic TGN–GraphMixer comparison.

Plan/status are read-only and need only Python. Scientific workers are retained
from the experiment package; this runner creates a new, separate run identity.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import uuid

from run_experiments import (ROOT, atomic_json, canonical_hash, digest, inventory,
                             read, require, run_lock, stamp, verify_unit)

CODE = ROOT / "experiments/architecture_comparison"
CONFIG = ROOT / "configs/architecture_comparison.json"
STAGES = ("preflight", "calibrate", "assets", "tune", "select", "train", "test", "evaluate", "tables")
GPU_STAGES = ("preflight", "tune", "train", "evaluate")


def units(phase, spec):
    if phase in ("calibrate", "assets"):
        return spec["tuning_blocks"] + spec["blocks"]
    if phase == "test":
        return spec["blocks"]
    if phase in ("tune", "train", "evaluate"):
        blocks = spec["tuning_blocks"] if phase == "tune" else spec["blocks"]
        fits = [f"{block}__{host}__{arm}" for block in blocks
                for host in spec["architectures"] for arm in spec["arms"]]
        return [f"{fit}__lr{i}" for fit in fits for i in range(3)] if phase == "tune" else fits
    return ["all"]


def dependencies(phase, name, spec):
    block = name.split("__")[0]
    if phase == "preflight":
        return []
    if phase == "calibrate":
        return [("preflight", "all")]
    if phase == "assets":
        return [("calibrate", block)]
    if phase == "tune":
        return [("assets", block), ("preflight", "all")]
    if phase == "select":
        return [("tune", fit) for fit in units("tune", spec)]
    if phase == "train":
        return [("assets", block), ("select", "all"), ("preflight", "all")]
    if phase == "test":
        # No test cohort is generated until every main model is sealed.
        return [("train", fit) for fit in units("train", spec)] + [("calibrate", block)]
    if phase == "evaluate":
        return [("test", block), ("train", name), ("assets", block), ("preflight", "all")]
    if phase == "tables":
        return [("evaluate", fit) for fit in units("evaluate", spec)]
    raise RuntimeError("Unknown stage: " + phase)


def source_inventory():
    result = {"experiments/architecture_comparison/" + k: v for k, v in inventory(CODE).items()}
    for path in (CONFIG, Path(__file__).resolve(), ROOT / "scripts/run_experiments.py"):
        result[path.relative_to(ROOT).as_posix()] = digest(path)
    require(read(CONFIG) == read(CODE / "SPEC.json"), "Public config differs from worker specification")
    return result


def software():
    return {"python": platform.python_version(), **{
        name: importlib.metadata.version(name) for name in ("numpy", "scipy", "pandas", "torch")}}


def gpu_environment(spec):
    import torch
    require(torch.cuda.is_available(), "The unchanged neural workers require a CUDA GPU")
    device = torch.cuda.get_device_name(0)
    require(any(part in device for part in spec["environment"]["allowed_gpu_name_substrings"]),
            "This protocol permits T4, L4 or A100; a different device needs a separately documented run")
    return {"cuda": torch.version.cuda, "device": device}


def initialize(run):
    identity = {"study": "architecture-comparison", "portable_runner_version": 1,
                "source_files": source_inventory(), "software": software(),
                "spec_sha256": digest(CONFIG)}
    path = run / "RUN.json"
    if path.exists():
        require(read(path)["identity"] == identity,
                "Code/configuration/software changed. Keep this run intact and use a new --run directory")
    else:
        atomic_json(path, {"identity": identity, "created_at": stamp(),
                          "original_colab_freeze_reused": False})
    return identity


def status(run, spec):
    if not (run / "RUN.json").exists():
        return {"run": str(run), "initialized": False, "science_executed": False}
    phases = {}
    for phase in STAGES:
        counts = {"complete_verified": 0, "incomplete": 0, "not_started": 0}
        for name in units(phase, spec):
            root = run / "units" / phase / name
            if (root / "COMPLETE.json").exists():
                verify_unit(run, phase, name, restore=False)
                counts["complete_verified"] += 1
            elif (root / "attempts").exists() and any((root / "attempts").iterdir()):
                counts["incomplete"] += 1
            else:
                counts["not_started"] += 1
        phases[phase] = counts
    return {"run": str(run), "phases": phases, "lock_present": (run / ".RUNNING.json").exists(),
            "code_matches": read(run / "RUN.json")["identity"]["source_files"] == source_inventory(),
            "science_executed_by_status": False}


def verified(run, phase, name, cache):
    key = (phase, name)
    if key not in cache:
        receipt, payload = verify_unit(run, phase, name, restore=False)
        # Receipts bind each upstream unit, not just its output path.
        expected = dependencies(phase, name, read(CONFIG))
        require(set(receipt["inputs"]) == {p + "/" + n for p, n in expected},
                "Dependency list changed: " + phase + "/" + name)
        for dep_phase, dep_name in expected:
            verified(run, dep_phase, dep_name, cache)
            path = run / "units" / dep_phase / dep_name / "COMPLETE.json"
            require(receipt["inputs"][dep_phase + "/" + dep_name] == digest(path),
                    "Dependency receipt changed: " + str(path))
        cache[key] = payload
    return cache[key]


def resumable_epochs(attempts, fit):
    """Find the longest contiguous, hash-verified epoch chain; never accept conflicts."""
    best, best_count, identities, epochs = None, 0, set(), {}
    for attempt in attempts:
        payload = attempt / "payload"
        count, gap = 0, False
        for epoch in range(1, 33):
            folder = payload / "epochs" / f"epoch_{epoch:03d}"
            seal = folder / "COMPLETE.json"
            if not seal.exists():
                gap = True
                continue
            require(not gap, "Noncontiguous checkpoint chain; preserve and inspect " + str(payload))
            record = read(seal)
            require(record["epoch"] == epoch and record["identity"]["fit"] == fit
                    and record["identity"]["spec_sha256"] == canonical_hash(read(CONFIG)),
                    "Checkpoint identity changed")
            require(set(record["files"]) == {"CHECKPOINT.pt", "TRAINING.json"}, "Incomplete epoch receipt")
            for filename, expected in record["files"].items():
                require((folder / filename).is_file() and not (folder / filename).is_symlink()
                        and digest(folder / filename) == expected, "Checkpoint checksum changed")
            history = read(folder / "TRAINING.json")
            require([row["epoch"] for row in history["epochs"]] == list(range(1, epoch + 1)),
                    "Checkpoint training history is not contiguous")
            identities.add(canonical_hash(record["identity"]))
            require(len(identities) == 1, "Prior attempts used different training inputs")
            require(epoch not in epochs or epochs[epoch] == record["files"], "Conflicting copies of one epoch")
            epochs[epoch] = record["files"]
            count = epoch
        if count > best_count:
            best, best_count = payload, count
    return best


def verify_fit_group(paths, expected):
    """Retain the original pre-selection/test pairing and training-budget gate."""
    require(set(paths) == set(expected), "The complete declared fit group is required")
    initialization, schedules, counts = {}, {}, {}
    for name, path in paths.items():
        report = read(path / "REPORT.json")
        block, host = name.split("__")[:2]
        require(report["fit"] == name and report["epoch"] == 32 and report["total_updates"] == 1024,
                "Completed fit does not satisfy the locked training budget")
        initialization.setdefault((block, host), set()).add(report["initialization_sha256"])
        counts.setdefault(host, set()).add(report["trainable_parameters"])
        history = read(path / "TRAINING.json")["epochs"]
        require(len(history) == 32 and [row["epoch"] for row in history] == list(range(1, 33)),
                "Completed epoch sequence is not contiguous")
        schedules.setdefault(block, set()).add(canonical_hash([row["schedule_sha256"] for row in history]))
    require(all(len(value) == 1 for value in initialization.values()), "Paired initialization differs")
    require(all(len(value) == 1 for value in counts.values()), "Within-host trainable capacity differs")
    require(all(len(value) == 1 for value in schedules.values()), "Paired minibatch schedules differ")


def worker_arguments(phase, name, output, inputs, spec, resume=None):
    """Assemble original worker arguments without importing scientific modules."""
    worker_phase = {"tune": "train", "tables": "analyze"}.get(phase, phase)
    args = [sys.executable, str(CODE / "matched_worker.py"), "--phase", worker_phase,
            "--output", str(output), "--spec", str(CONFIG)]
    block = name.split("__")[0]
    if phase == "calibrate":
        args += ["--block", name]
    elif phase in ("assets", "test"):
        args += ["--block", name, "--calibration", str(inputs[("calibrate", block)])]
    elif phase in ("tune", "train"):
        host = name.split("__")[1]
        lr = (spec["learning_rates"][int(name.rsplit("lr", 1)[1])] if phase == "tune" else
              read(inputs[("select", "all")] / "SELECTED_RATES.json")["learning_rates"][host])
        args += ["--fit", name, "--assets", str(inputs[("assets", block)]), "--lr", str(lr)]
        if resume is not None:
            args += ["--resume", str(resume)]
    elif phase == "select":
        for fit in units("tune", spec):
            args += ["--input", str(inputs[("tune", fit)])]
    elif phase == "evaluate":
        args += ["--fit", name, "--test", str(inputs[("test", block)]),
                 "--assets", str(inputs[("assets", block)]),
                 "--checkpoint", str(inputs[("train", name)] / "model.pt")]
    elif phase == "tables":
        for fit in units("evaluate", spec):
            args += ["--evaluation", str(inputs[("evaluate", fit)])]
    return args


def execute_unit(run, phase, name, spec, retry, cache):
    root = run / "units" / phase / name
    if (root / "COMPLETE.json").exists():
        verified(run, phase, name, cache)
        print(json.dumps({"phase": phase, "unit": name, "status": "complete_verified_skip"}), flush=True)
        return
    inputs = {key: verified(run, *key, cache) for key in dependencies(phase, name, spec)}
    if phase in ("select", "test"):
        fit_phase = "tune" if phase == "select" else "train"
        verify_fit_group({n: path for (p, n), path in inputs.items() if p == fit_phase}, units(fit_phase, spec))
    attempts = sorted((root / "attempts").glob("*"))
    require(not attempts or retry, f"Incomplete attempt: {phase}/{name}. Inspect it before --retry-failed")
    identity = {"run": canonical_hash(read(run / "RUN.json")["identity"]), "phase": phase, "unit": name}
    for prior in attempts:
        require(read(prior / "RESERVATION.json")["identity"] == identity, "Prior attempt identity changed")
    resume = resumable_epochs(attempts, name) if phase in ("tune", "train") else None
    attempt = root / "attempts" / (stamp() + "_" + uuid.uuid4().hex[:10])
    output = attempt / "payload"
    output.mkdir(parents=True)
    atomic_json(attempt / "RESERVATION.json", {"identity": identity, "resume": str(resume) if resume else None})
    job = {"run": str(run), "phase": phase, "unit": name, "output": str(output),
           "inputs": {p + "/" + n: str(path) for (p, n), path in inputs.items()},
           "resume": str(resume) if resume else None, "identity": identity}
    atomic_json(attempt / "JOB.json", job)
    started = time.monotonic()
    try:
        env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                   MKL_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        with (attempt / "WORKER.log").open("x") as log:
            process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_worker", "--execute",
                                        "--job", str(attempt / "JOB.json")],
                                       env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            try:
                for line in process.stdout:
                    log.write(line); log.flush(); print(line, end="", flush=True)
                rc = process.wait()
            except BaseException:
                process.terminate(); process.wait()
                raise
        require(rc == 0 and (output / "REPORT.json").is_file(), "Worker failed; inspect " + str(attempt / "WORKER.log"))
        receipt = {"identity": identity, "payload": output.relative_to(root).as_posix(),
                   "files": inventory(output), "inputs": {p + "/" + n: digest(run / "units" / p / n / "COMPLETE.json")
                   for p, n in inputs}, "elapsed_seconds": time.monotonic() - started}
        atomic_json(root / "COMPLETE.json", receipt)
        verified(run, phase, name, cache)
        print(json.dumps({"phase": phase, "unit": name, "status": "complete"}), flush=True)
    except BaseException as error:
        atomic_json(attempt / "FAILURE.json", {"error": repr(error), "evidence_preserved": True})
        raise
    finally:
        atomic_json(attempt / "SETTLEMENT.json", {"seconds": time.monotonic() - started})


def worker(job_path):
    job = read(job_path); run = Path(job["run"]); spec = read(CONFIG)
    identity = initialize(run)
    require(job["identity"] == {"run": canonical_hash(identity), "phase": job["phase"], "unit": job["unit"]},
            "Worker run identity changed")
    phase, name = job["phase"], job["unit"]
    require(phase in STAGES and name in units(phase, spec), "Undeclared worker unit")
    # Parent verifies all dependency hashes under the exclusive run lock. Worker
    # paths are the immutable payload paths recorded in those receipts.
    inputs = {tuple(key.split("/", 1)): Path(value) for key, value in job["inputs"].items()}
    require(set(inputs) == set(dependencies(phase, name, spec)), "Worker dependencies changed")
    if phase in GPU_STAGES:
        current = gpu_environment(spec)
        if phase != "preflight":
            prior = read(inputs[("preflight", "all")] / "REPORT.json")["gpu"]
            require(current == prior, "GPU/CUDA changed since preflight; use the original runtime")
    if phase == "preflight":
        sys.path.insert(0, str(CODE))
        from matched_models import preflight_fixture
        report = preflight_fixture("cuda")
        report.update(phase="preflight", software=software(), gpu=current)
        atomic_json(Path(job["output"]) / "REPORT.json", report)
    else:
        arguments = worker_arguments(phase, name, Path(job["output"]), inputs, spec,
                                     Path(job["resume"]) if job["resume"] else None)
        # Replace this worker, so an interrupted parent can stop the scientific
        # process itself instead of leaving a nested training process behind.
        os.execv(sys.executable, arguments)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "status", "all", "unlock", "_worker") + STAGES)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/architecture-comparison")
    parser.add_argument("--unit", help="One exact block/fit from plan; unavailable with all")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--old-runtime-stopped", action="store_true")
    parser.add_argument("--job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(); spec = read(CONFIG); run = args.run.resolve()
    if args.phase == "plan":
        print(json.dumps({"study": spec["study"], "run": str(run), "units": {p: units(p, spec) for p in STAGES},
                          "neural_fits": 176, "test_generation_requires": "all 128 completed main fits",
                          "scientific_work_executed": False}, indent=2)); return
    if args.phase == "status":
        print(json.dumps(status(run, spec), indent=2)); return
    require(args.execute, "No work started. Add --execute to run the requested stage")
    if args.phase == "_worker":
        require(args.job is not None, "Missing worker job")
        worker(args.job); return
    if args.phase == "unlock":
        require(args.old_runtime_stopped, "Confirm the previous process has stopped with --old-runtime-stopped")
        lock = run / ".RUNNING.json"
        require(lock.is_file(), "No stale lock")
        target = run / "lock_history" / (stamp() + "_manual_recovery.json")
        target.parent.mkdir(parents=True, exist_ok=True); lock.rename(target); return
    require(args.phase != "all" or args.unit is None, "Choose one stage when using --unit")
    require(not run.is_relative_to(CODE) and run != ROOT and not ROOT.is_relative_to(run),
            "Choose a separate output directory, not the repository or its parent")
    subprocess.run([sys.executable, str(ROOT / "scripts/check_repository.py")], check=True)
    with run_lock(run):
        initialize(run)
        cache = {}
        for phase in STAGES if args.phase == "all" else (args.phase,):
            selected = [args.unit] if args.unit else units(phase, spec)
            require(all(name in units(phase, spec) for name in selected), "Undeclared unit")
            for name in selected:
                execute_unit(run, phase, name, spec, args.retry_failed, cache)


if __name__ == "__main__":
    main()
