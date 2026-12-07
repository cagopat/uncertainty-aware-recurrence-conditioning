"""Standard-library-only immutable evidence helpers for the Wikipedia comparison."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import uuid


def require(value, message):
    if not value:
        raise RuntimeError(message)


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def canonical_hash(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Missing or linked file: '+str(path))
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def loads(value):
    def bad(item):
        raise ValueError('Nonfinite JSON: '+item)
    def unique(pairs):
        result = {}
        for key, item in pairs:
            require(key not in result, 'Duplicate JSON key: '+key)
            result[key] = item
        return result
    return json.loads(value, parse_constant=bad, object_pairs_hook=unique)


def read_json(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 100*1024**2,
            'Missing, linked or oversized JSON: '+str(path))
    return loads(path.read_bytes())


def safe_file(root, name):
    require(isinstance(name, str) and name and '\\' not in name, 'Invalid relative path')
    relative = PurePosixPath(name)
    require(not relative.is_absolute() and '..' not in relative.parts and '.' not in relative.parts,
            'Unsafe relative path: '+name)
    root = Path(root).resolve()
    path = root.joinpath(*relative.parts)
    require(root in path.resolve().parents, 'Path escaped root: '+name)
    cursor = path
    while cursor != root:
        require(not cursor.is_symlink(), 'Linked path component: '+str(cursor))
        cursor = cursor.parent
    return path


def immutable_bytes(path, value):
    path = Path(path)
    require(not path.is_symlink(), 'Linked output: '+str(path))
    if path.exists():
        require(path.is_file() and path.read_bytes() == value, 'Existing evidence differs: '+str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())


def immutable_json(path, value):
    immutable_bytes(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False)+'\n').encode())


def copy_exact(source, destination, expected=None):
    digest = sha(source)
    require(expected is None or digest == expected, 'Source hash mismatch: '+str(source))
    destination = Path(destination)
    if destination.exists():
        require(sha(destination) == digest, 'Existing destination differs: '+str(destination))
        return
    require(not destination.is_symlink(), 'Linked destination')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Path(source).open('rb') as src, destination.open('xb') as dst:
        shutil.copyfileobj(src, dst)
    require(sha(destination) == digest, 'Copy verification failed')


def inventory(root):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), 'Expected regular directory: '+str(root))
    result = {}
    for path in sorted(root.rglob('*')):
        require(not path.is_symlink(), 'Linked evidence: '+str(path))
        if path.is_file():
            result[path.relative_to(root).as_posix()] = sha(path)
    return result


def verify_package(root, expected=None):
    root = Path(root)
    require(not root.is_symlink(), 'Linked package root')
    manifest = root/'PACKAGE_MANIFEST.json'
    require(expected is None or sha(manifest) == expected, 'Package manifest differs')
    value = read_json(manifest)
    require(isinstance(value.get('files'), dict) and value['files'], 'Empty source manifest')
    for name, digest in value['files'].items():
        require(sha(safe_file(root, name)) == digest, 'Package changed: '+name)
    return value


def verify_payload(payload, receipt, identity=None):
    require(identity is None or receipt['identity'] == identity, 'Result identity differs')
    files = inventory(payload)
    require(files == receipt['files'] and len(files) == receipt['file_count'] and
            canonical_hash(files) == receipt['content_sha256'], 'Sealed payload changed: '+str(payload))
    return receipt


@contextmanager
def session_lock(remote, old_runtime_stopped=False):
    remote = Path(remote)
    lock = remote/'ACTIVE_SESSION.json'
    if lock.exists():
        require(old_runtime_stopped, 'Active/stale lock exists. Stop its runtime before explicit recovery.')
        immutable_json(remote/'lock_recovery'/(stamp()+'_'+uuid.uuid4().hex[:8]+'.json'),
                       {'previous_lock': read_json(lock), 'user_confirmed_old_runtime_stopped': True})
        lock.unlink()
    token = uuid.uuid4().hex
    immutable_json(lock, {'token': token, 'pid': os.getpid(), 'started_at': stamp()})
    try:
        yield
    finally:
        if lock.exists() and read_json(lock).get('token') == token:
            lock.unlink()
