#!/usr/bin/env python3
"""Fresh dynamic-context comparison. Planning and status never run science."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import uuid

from run_experiments import (ROOT, atomic_json, canonical_hash, copy_exact, digest,
                             environment, inventory, read, require, run_lock, stamp)

CODE = ROOT / "experiments/dynamic_context"
CONFIG = ROOT / "configs/dynamic_context.json"
PHASES = ("preflight", "assets", "baselines", "train", "evaluate", "tables")
sys.path.insert(0, str(CODE))
from dynamic_io import result_payload


def block_name(block):
    return f"B{block:02d}"


def units(spec, phase):
    blocks = [block_name(b) for b in spec["blocks"]]
    if phase in ("assets", "baselines", "evaluate"):
        return blocks
    if phase == "train":
        return [b + "__" + arm for b in blocks for arm in spec["neural_arms"]]
    return ["all"]


def specification():
    spec = read(CONFIG)
    require(spec == read(CODE / "SPEC.json"), "Public configuration and scientific package disagree")
    require(spec["blocks"] == list(range(8)) and spec["neural_arms"] ==
            ["tgn_raw", "tgn_hard", "tgn_soft", "mlp", "gru"], "Block/arm contract changed")
    require((spec["train_pairs"], spec["validation_pairs"], spec["test_pairs"],
             spec["epochs"], spec["updates_per_fit"]) == (2048, 512, 4096, 16, 512),
            "The fixed study budget changed")
    require(spec["training_horizons"] == spec["evaluation_horizons"] == list(range(1, 9)),
            "All eight horizons must be taught and evaluated")
    return spec


def sources():
    files = {"experiments/dynamic_context/" + k: v for k, v in inventory(CODE).items()}
    for path in (CONFIG, Path(__file__).resolve(), ROOT / "scripts/run_experiments.py"):
        files[path.relative_to(ROOT).as_posix()] = digest(path)
    return files


def checked_run_dir(value):
    path = Path(value).expanduser().absolute()
    require(not path.is_symlink() and not any(p.is_symlink() for p in path.parents), "Symlink run path")
    path = path.resolve()
    require(path != ROOT and path not in ROOT.parents and path != Path(path.anchor), "Unsafe output root")
    if ROOT in path.parents:
        require(ROOT / "runs" in path.parents, "Use runs/ for outputs inside the repository")
    return path


def initialize(args, spec, neural):
    run = args.run_dir
    old = read(run / "RUN.json") if (run / "RUN.json").is_file() else None
    allow = args.allow_environment_differences or bool(old and old["allow_environment_differences"])
    require(not old or not allow or old["allow_environment_differences"],
            "Portability policy cannot change inside a run")
    software, gpu, differences = environment(spec, neural, allow)
    identity = {"study": "dynamic-context", "workflow": "fresh-public-rerun/1",
                "source_files": sources(), "software": software,
                "spec_sha256": digest(CONFIG), "allow_environment_differences": allow}
    if old:
        require(old["identity"] == identity, "Source, settings or software changed; use a new run directory")
    else:
        atomic_json(run / "RUN.json", {"identity": identity,
                    "allow_environment_differences": allow, "created_at": stamp()})
    copy_exact(CONFIG, run / "source/SPEC.json")
    if neural:
        atomic_json(run / "GPU.json", {"runtime": gpu, "differences": differences})
    return identity


def pointer(run, phase, unit):
    return Path(run) / "results" / phase / unit / "RESULT.json"


def verified(run, phase, unit):
    payload = result_payload(run, phase, unit)
    record = read(pointer(run, phase, unit))
    identity = record["identity"]
    require(identity["run"] == canonical_hash(read(Path(run) / "RUN.json")["identity"])
            and identity["phase"] == phase and identity["unit"] == unit,
            "Completed unit belongs to another run")
    for key, expected in identity["dependencies"].items():
        upstream_phase, upstream_unit = key.split("/", 1)
        require(digest(pointer(run, upstream_phase, upstream_unit)) == expected,
                "Upstream receipt changed: " + key)
    return payload


def all_fit_barrier(run, spec):
    """No test generation until every fitted method and matched training fit is sealed."""
    deps = {}
    for phase in ("assets", "baselines", "train"):
        for name in units(spec, phase):
            verified(run, phase, name)
            deps[phase + "/" + name] = digest(pointer(run, phase, name))
    for block in spec["blocks"]:
        inputs, orders, initial = [], [], []
        for arm in spec["neural_arms"]:
            payload = verified(run, "train", block_name(block) + "__" + arm)
            report = read(payload / "REPORT.json")
            require(report["arm"] == arm and report["model_seed"] == spec["seeds"]["model_base"] + block
                    and report["batch_seed"] == spec["seeds"]["batch_base"] + block * 100,
                    "Training arm or seed changed")
            require(report["total_updates"] == spec["updates_per_fit"] and
                    report["target_presentations"] == spec["epochs"] * spec["train_pairs"] * 8,
                    "Training budget changed")
            require(digest(payload / "final.pt") == digest(payload / "epoch_016/checkpoint.pt"),
                    "Selection must be final epoch 16")
            inputs.append(report["input_hashes"])
            schedule = []
            for epoch in range(1, spec["epochs"] + 1):
                row = read(payload / f"epoch_{epoch:03d}/REPORT.json")
                require(row["epoch"] == epoch and row["updates"] == spec["updates_per_epoch"],
                        "Epoch budget changed")
                schedule.append(row["order_canonical_sha256"])
            orders.append(schedule)
            if arm.startswith("tgn_"):
                initial.append(report["initial_parameter_sha256"])
        require(all(x == inputs[0] for x in inputs), "Neural input files differ")
        require(all(x == orders[0] for x in orders), "Actual batch orders differ")
        require(len(set(initial)) == 1, "TGN initial parameters differ")
    return deps


def dependencies(run, spec, phase, name):
    if phase == "preflight":
        return {}
    verified(run, "preflight", "all")
    keys = [("preflight", "all")]
    if phase == "baselines":
        keys += [("assets", name)]
    elif phase == "train":
        keys += [(p, name.split("__", 1)[0]) for p in ("assets", "baselines")]
    elif phase == "evaluate":
        return all_fit_barrier(run, spec)
    elif phase == "tables":
        keys += [("evaluate", b) for b in units(spec, "evaluate")]
    for p, n in keys:
        verified(run, p, n)
    return {p + "/" + n: digest(pointer(run, p, n)) for p, n in keys}


def execute_unit(args, spec, phase, name):
    run = args.run_dir
    deps = dependencies(run, spec, phase, name)
    identity = {"run": canonical_hash(read(run / "RUN.json")["identity"]),
                "phase": phase, "unit": name, "dependencies": deps}
    root = run / "results" / phase / name
    if pointer(run, phase, name).is_file():
        result_payload(run, phase, name, identity)
        print(json.dumps({"phase": phase, "unit": name, "status": "verified_complete_skip"}), flush=True)
        return
    attempts = root / "attempts"
    if attempts.exists() and any(attempts.iterdir()):
        require(args.retry_failed and args.old_runtime_stopped,
                "Inspect the incomplete attempt; retry needs --retry-failed --old-runtime-stopped")
    attempt = stamp() + "_" + uuid.uuid4().hex[:10]
    folder = attempts / attempt
    payload = folder / "payload"
    payload.mkdir(parents=True, exist_ok=False)
    job = {"run": str(run), "phase": phase, "unit": name, "output": str(payload), "identity": identity}
    atomic_json(folder / "JOB.json", job)
    started = time.monotonic()
    try:
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2", CUBLAS_WORKSPACE_CONFIG=":4096:8")
        with (folder / "WORKER.log").open("x") as log:
            proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "_worker",
                                     "--job", str(folder / "JOB.json"), "--execute"],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
            try:
                for line in proc.stdout:
                    log.write(line); log.flush(); print(line, end="", flush=True)
                require(proc.wait() == 0, "Worker failed; inspect " + str(folder / "WORKER.log"))
            finally:
                if proc.poll() is None:
                    proc.terminate(); proc.wait()
        require((payload / "REPORT.json").is_file(), "Worker did not leave a complete report")
        complete = {"identity": identity, "files": inventory(payload), "completed_at": stamp(),
                    "elapsed_seconds": time.monotonic() - started}
        atomic_json(folder / "COMPLETE.json", complete)
        atomic_json(pointer(run, phase, name), {"attempt": attempt, "identity": identity,
                    "complete_sha256": digest(folder / "COMPLETE.json")})
        verified(run, phase, name)
        print(json.dumps({"phase": phase, "unit": name, "status": "complete"}), flush=True)
    except BaseException as exc:
        atomic_json(folder / ("FAILURE_" + uuid.uuid4().hex[:8] + ".json"),
                    {"error": repr(exc), "traceback": traceback.format_exc(), "evidence_preserved": True})
        raise


def asset_worker(spec, block, out):
    import numpy as np
    from dynamic_probability import generate
    for split, count, seed in (("train", spec["train_pairs"], spec["seeds"]["train_base"] + block),
                               ("val", spec["validation_pairs"], spec["seeds"]["validation_base"] + block)):
        data = generate(count, seed)
        np.savez_compressed(out / (split + ".npz"), **{k: data[k] for k in ("own", "neighbor", "labels")})
        np.savez_compressed(out / (split + "_PRIVATE.npz"),
                            **{k: v for k, v in data.items() if k not in ("own", "neighbor", "labels")})
    atomic_json(out / "REPORT.json", {"block": block, "fresh_generation": True,
                "private_truth_not_fit_input": True, "future_candidate_training_labels_permitted": True})


def baseline_worker(run, block, out):
    import numpy as np
    from dynamic_numeric import canonical_period_masses
    from dynamic_probability import fit_hmm, fit_clock, fit_logistic, infer, infer_clock, predict_logistic
    from dynamic_worker import load_npz
    assets = verified(run, "assets", block_name(block))
    train, val = load_npz(assets / "train.npz"), load_npz(assets / "val.npz")
    hmm, clock = fit_hmm(train), fit_clock(train)
    atomic_json(out / "HMM.json", hmm); atomic_json(out / "CLOCK.json", clock)
    ti = infer(train["own"], train["neighbor"], hmm["selected_theta"])
    vi = infer(val["own"], val["neighbor"], hmm["selected_theta"])
    for data, prediction in ((train, ti), (val, vi)):
        prediction["period_probability"] = canonical_period_masses(prediction["period_probability"], len(data["own"]))
    np.savez_compressed(out / "PERIOD_INPUTS.npz", train=ti["period_probability"], val=vi["period_probability"])
    logistic = fit_logistic(train, ti["period_probability"])
    atomic_json(out / "LOGISTIC.json", logistic)
    np.savez_compressed(out / "VALIDATION_PREDICTIONS.npz", fitted_hmm=vi["probability"],
                        fitted_clock=infer_clock(val["own"], clock["selected_theta"])["probability"],
                        logistic=predict_logistic(val["own"], val["neighbor"], vi["period_probability"], logistic))
    atomic_json(out / "REPORT.json", {"block": block, "fits": ["fitted_hmm", "fitted_clock", "logistic"],
                "validation_usage": "report only; never selection", "truth_arrays_opened": False,
                "numerical_amendment_version": "1.0.1", "all_fits_fresh_including_block_zero": True})


def train_worker(run, spec, name, out):
    from dynamic_worker import train
    block_id, arm = name.split("__", 1)
    block = int(block_id[1:])
    staged = out.parent / "training_inputs"
    for phase, filenames in (("assets", ("train.npz", "val.npz")),
                             ("baselines", ("HMM.json", "CLOCK.json", "LOGISTIC.json", "PERIOD_INPUTS.npz"))):
        source = verified(run, phase, block_id)
        for filename in filenames:
            copy_exact(source / filename, staged / filename)
    train(staged, out, arm, spec["seeds"]["model_base"] + block,
          spec["seeds"]["batch_base"] + block * 100, device="cuda")


def evaluate_worker(run, spec, block, out):
    import numpy as np
    from dynamic_probability import generate, infer, infer_clock, predict_logistic, true_theta
    from dynamic_worker import load_model, predict
    barrier = all_fit_barrier(run, spec)
    baseline = verified(run, "baselines", block_name(block))
    data = generate(spec["test_pairs"], spec["seeds"]["test_base"] + block)
    np.savez_compressed(out / "DATA.npz", **data)
    hmm, clock, logistic = [read(baseline / filename) for filename in ("HMM.json", "CLOCK.json", "LOGISTIC.json")]
    own = data["own"]
    known_own = infer(own, data["neighbor"], true_theta(), use_context=False)["probability"]
    forecasts, posterior = {}, {}
    for condition, nkey in (("shared", "neighbor"), ("independent", "neighbor_independent")):
        neighbor = data[nkey]
        fitted = infer(own, neighbor, hmm["selected_theta"])
        masses = fitted["period_probability"]
        posterior[condition + "__period_probability"] = masses
        posterior[condition + "__state_probability"] = fitted["state_probability"]
        values = {"fitted_hmm": fitted["probability"],
                  "fitted_clock": infer_clock(own, clock["selected_theta"])["probability"],
                  "logistic": predict_logistic(own, neighbor, masses, logistic),
                  "frequency16": np.repeat(((own.sum(axis=1) + 1.) / 18.)[:, None], 8, axis=1),
                  "known_own": known_own,
                  "known_context": infer(own, neighbor, true_theta())["probability"] if condition == "shared" else known_own.copy()}
        forecasts.update({key + "__" + condition: value for key, value in values.items()})
        for arm in spec["neural_arms"]:
            model = load_model(verified(run, "train", block_name(block) + "__" + arm), device="cuda")
            result = predict(model, own, neighbor, masses, batch=64)
            key = arm + "__" + condition
            forecasts[key], forecasts[key + "__logits"] = result["probability"], result["logits"]
            atomic_json(out / (key + "__GUARDS.json"), result["guards"])
            if result.get("first_arrays") is not None:
                np.savez_compressed(out / (key + "__FIRST_INPUTS.npz"), **result["first_arrays"])
            del model
    for key, value in forecasts.items():
        require(value.shape == (spec["test_pairs"], 8) and np.isfinite(value).all(), "Invalid forecast: " + key)
        if not key.endswith("__logits"):
            require(np.all((value >= 0) & (value <= 1)), "Forecast outside probability range: " + key)
    np.savez_compressed(out / "PREDICTIONS.npz", **forecasts)
    np.savez_compressed(out / "POSTERIORS.npz", **posterior)
    atomic_json(out / "REPORT.json", {"block": block, "test_seed": spec["seeds"]["test_base"] + block,
                "all_fit_barrier": barrier, "no_test_selection": True,
                "independent_condition": "deployment shift only; no matched null training"})


def worker(job_path):
    job = read(job_path)
    run, out = Path(job["run"]), Path(job["output"])
    spec = specification()
    saved = read(run / "RUN.json")
    require(saved["identity"]["source_files"] == sources(), "Bound code changed before worker execution")
    phase, name = job["phase"], job["unit"]
    require(phase in PHASES and name in units(spec, phase), "Unknown worker unit")
    require(job["identity"] == {"run": canonical_hash(saved["identity"]), "phase": phase, "unit": name,
            "dependencies": dependencies(run, spec, phase, name)}, "Worker identity/dependencies changed")
    neural = phase in ("preflight", "train", "evaluate")
    software, gpu, differences = environment(spec, neural, saved["allow_environment_differences"])
    require(software == saved["identity"]["software"], "Worker software differs from the bound runtime")
    if neural:
        require(read(run / "GPU.json") == {"runtime": gpu, "differences": differences}, "GPU runtime changed")
        import torch
        torch.set_num_threads(spec["environment"]["threads"])
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if phase == "preflight":
        from dynamic_models import preflight_fixture
        atomic_json(out / "REPORT.json", {"fixture": preflight_fixture("cuda"), "passed": True,
                    "scientific_training_updates": 0, "runtime": gpu})
    elif phase == "assets":
        asset_worker(spec, int(name[1:]), out)
    elif phase == "baselines":
        baseline_worker(run, int(name[1:]), out)
    elif phase == "train":
        train_worker(run, spec, name, out)
    elif phase == "evaluate":
        evaluate_worker(run, spec, int(name[1:]), out)
    else:
        from dynamic_analysis import analyze
        analyze(run, out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("plan", "status", "all", "unlock", "_worker") + PHASES)
    parser.add_argument("--run-dir", type=checked_run_dir, default=ROOT / "runs/dynamic-context")
    parser.add_argument("--unit", help="One listed block or training unit; no subset test bypass")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-environment-differences", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--old-runtime-stopped", action="store_true")
    parser.add_argument("--job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    spec = specification()
    if args.phase == "plan":
        print(json.dumps({"study": "Dynamic-context predictive value", "run_dir": str(args.run_dir),
              "units": {p: units(spec, p) for p in PHASES}, "epochs_per_fit": spec["epochs"],
              "trained_horizons": spec["training_horizons"], "fresh_inputs": True,
              "old_Drive_archives_required": False, "science_executed": False}, indent=2))
        return
    if args.phase == "status":
        rows = {}
        for phase in PHASES:
            for name in units(spec, phase):
                key = phase + "/" + name
                if pointer(args.run_dir, phase, name).is_file():
                    verified(args.run_dir, phase, name)
                    rows[key] = "verified_complete"
                else:
                    attempts = pointer(args.run_dir, phase, name).parent / "attempts"
                    rows[key] = "incomplete_attempt" if attempts.exists() and any(attempts.iterdir()) else "not_started"
        print(json.dumps(rows, indent=2)); return
    require(args.execute, "Scientific work and output changes require --execute; plan/status are read-only")
    subprocess.run([sys.executable, str(ROOT / "scripts/check_repository.py")], check=True)
    if args.phase == "_worker":
        require(args.job is not None, "Worker job required")
        worker(args.job); return
    if args.phase == "unlock":
        require(args.old_runtime_stopped, "Only unlock after confirming the previous runtime stopped")
        lock = args.run_dir / ".RUNNING.json"
        require(lock.is_file() and not lock.is_symlink(), "No safe lock to retire")
        target = args.run_dir / "lock_history" / (stamp() + "_recovered.json")
        target.parent.mkdir(parents=True, exist_ok=True); lock.rename(target); return
    phases = PHASES if args.phase == "all" else (args.phase,)
    require(not args.unit or args.phase != "all", "Choose one explicit phase with --unit")
    with run_lock(args.run_dir):
        initialize(args, spec, any(p in ("preflight", "train", "evaluate") for p in phases))
        for phase in phases:
            names = units(spec, phase)
            if args.unit:
                require(args.unit in names, "Unknown unit for " + phase)
                names = [args.unit]
            for name in names:
                execute_unit(args, spec, phase, name)


if __name__ == "__main__":
    main()
