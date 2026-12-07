"""DC1 immutable evidence helpers. Standard library only; no science on import."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shutil
import stat
import uuid
import zipfile


def require(value, message):
    if not value:
        raise RuntimeError(message)


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size < 128*1024**2,
            f"Missing, symlinked or oversized JSON: {path}")
    return json.loads(path.read_text(), object_pairs_hook=_unique,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(not path.is_symlink(), f"Symlink output: {path}")
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def immutable_json(path, value):
    path = Path(path)
    if path.exists():
        require(read_json(path) == value, f"Immutable JSON differs: {path}")
    else:
        write_json(path, value)


def publish_json(path, value):
    """Publish a new JSON by same-directory rename while session lock is held.

    A crash can leave an unreferenced temporary receipt, never a deliberately
    accepted truncated RESULT pointer. Existing targets are never replaced.
    """
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), f"Receipt already exists: {path}")
    temporary = path.parent/("."+path.name+".pending_"+uuid.uuid4().hex)
    write_json(temporary, value)
    require(read_json(temporary) == value, "Receipt read-back failed")
    require(not path.exists(), f"Concurrent receipt publication: {path}")
    os.replace(temporary, path)


def safe_relative(name):
    require(isinstance(name, str) and name and "\\" not in name and "\x00" not in name, "Invalid relative name")
    p = PurePosixPath(name)
    require(not p.is_absolute() and ".." not in p.parts and ":" not in p.parts[0] and p.as_posix() == name,
            f"Unsafe relative path: {name}")
    return p


def safe_file(root, name):
    p = Path(root)
    require(not p.is_symlink(), "Symlink root")
    for part in safe_relative(name).parts:
        p = p / part
        require(not p.is_symlink(), f"Symlink path: {p}")
    require(p.is_file(), f"Missing file: {p}")
    return p


def copy_exact(source, target, expected=None):
    source, target = Path(source), Path(target)
    require(source.is_file() and not source.is_symlink(), f"Invalid source: {source}")
    expected = sha(source) if expected is None else expected
    require(sha(source) == expected, f"Source changed: {source}")
    require(not target.is_symlink() and all(not p.is_symlink() for p in target.parents), "Symlink destination")
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        require(target.is_file() and sha(target) == expected, f"Existing destination differs: {target}")
    else:
        with source.open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst, 8*1024*1024)
        require(sha(target) == expected, f"Copy verification failed: {target}")


def inventory(root):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), f"Invalid root: {root}")
    result = {}
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink() and (p.is_file() or p.is_dir()), f"Unsafe member: {p}")
        if p.is_file():
            result[p.relative_to(root).as_posix()] = sha(p)
    return result


def verify_package(root):
    root = Path(root)
    manifest = read_json(root/"PACKAGE_MANIFEST.json")
    require(isinstance(manifest.get("files"), dict) and manifest["files"], "Empty package manifest")
    for name, digest in manifest["files"].items():
        require(sha(safe_file(root, name)) == digest, f"Package changed: {name}")
    return manifest


def copy_package(source, target):
    source, target = Path(source), Path(target)
    manifest = verify_package(source)
    for name, digest in manifest["files"].items():
        copy_exact(safe_file(source, name), target/name, digest)
    copy_exact(source/"PACKAGE_MANIFEST.json", target/"PACKAGE_MANIFEST.json")


def result_payload(remote, phase, unit, identity=None):
    remote = Path(remote)
    root = remote/"results"/phase/unit
    pointer = root/"RESULT.json"
    require(pointer.is_file(), f"Missing completed unit: {phase}/{unit}")
    receipt = read_json(pointer)
    if identity is not None:
        require(receipt["identity"] == identity, f"Unit identity differs: {phase}/{unit}")
    attempt = safe_relative(receipt["attempt"])
    require(len(attempt.parts) == 1, "Invalid attempt ID")
    complete_path = root/"attempts"/attempt/"COMPLETE.json"
    complete = read_json(complete_path)
    require(sha(complete_path) == receipt["complete_sha256"] and complete["identity"] == receipt["identity"],
            f"Completion receipt mismatch: {phase}/{unit}")
    payload = complete_path.parent/"payload"
    require(inventory(payload) == complete["files"], f"Completed payload changed: {phase}/{unit}")
    return payload


@contextmanager
def session_lock(remote, old_runtime_stopped=False):
    remote = Path(remote)
    remote.mkdir(parents=True, exist_ok=True)
    lock = remote/"SESSION_RUNNING.json"
    if lock.exists():
        require(old_runtime_stopped, f"Existing/stale lock: {lock}. Confirm old runtime stopped before recovery.")
        old = read_json(lock)
        retired = remote/"preserved_locks"/(stamp()+"_"+uuid.uuid4().hex[:8]+".json")
        retired.parent.mkdir(parents=True, exist_ok=True)
        os.replace(lock, retired)
    token = uuid.uuid4().hex
    write_json(lock, {"token": token, "created_at": stamp(), "pid": os.getpid(),
                      "policy": "Only explicitly confirmed stopped runtimes may retire this lock"})
    try:
        yield
    finally:
        if lock.exists() and read_json(lock).get("token") == token:
            retired = remote/"preserved_locks"/("completed_"+stamp()+"_"+token[:8]+".json")
            retired.parent.mkdir(parents=True, exist_ok=True)
            os.replace(lock, retired)

