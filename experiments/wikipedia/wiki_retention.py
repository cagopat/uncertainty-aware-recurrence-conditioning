"""Shared-feature validation and prospective score retention; no model execution.

Only superseded best-score and bounded-recovery checkpoint files CREATED IN THE
CURRENT ATTEMPT may be retired. Metrics, ranks and retirement hashes remain.
Earlier namespaces and failed-attempt directories are always read-only inputs.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import numpy as np


POLICY = 'bounded_wikipedia_best_scores_latest_two_and_best_checkpoints_v1'


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    """Publish complete JSON under the current session's single-writer lock.

    Interrupted pending files remain as failure evidence. A completed final
    metrics name is the epoch commit marker; it never exposes half-written JSON.
    """
    path = Path(path)
    require(not path.exists() and not path.is_symlink(), 'Refusing to overwrite existing JSON evidence')
    descriptor, pending_name = tempfile.mkstemp(prefix='.'+path.name+'.pending_', dir=path.parent)
    pending = Path(pending_name)
    with os.fdopen(descriptor, 'w', encoding='utf-8') as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')
        handle.flush()
        os.fsync(handle.fileno())
    require(not path.exists() and not path.is_symlink(), 'JSON destination appeared during publication')
    pending.rename(path)


def save_arrays(path, arrays):
    """Exclusive creation prevents accidental overwrite of any evidence."""
    with Path(path).open('xb') as handle:
        np.savez_compressed(handle, **arrays)


def initialize_retention(out):
    out = Path(out)
    require(out.is_dir() and not out.is_symlink(), 'Retention requires a new regular attempt directory')
    marker = out/'RETENTION_POLICY.json'
    expected = {'policy': POLICY, 'attempt': str(out.resolve()),
                'retire': 'Superseded best-validation scores and epoch checkpoints outside latest two plus best, created in this attempt only',
                'preserve': 'Latest two and best epoch checkpoints, all metrics, per-query ranks, retirement ledgers and failed attempts'}
    if marker.exists():
        require(json.loads(marker.read_text()) == expected, 'Retention ownership differs')
    else:
        write_json(marker, expected)


def retire_superseded(out, previous, replacement, committed_metric):
    """Commit replacement+metric first, record hashes, then unlink this one file."""
    out, previous, replacement, committed_metric = map(Path, (out, previous, replacement, committed_metric))
    marker = json.loads((out/'RETENTION_POLICY.json').read_text())
    require(marker['policy'] == POLICY and marker['attempt'] == str(out.resolve()), 'Wrong retention owner')
    for path in (previous, replacement, committed_metric):
        require(path.parent.resolve() == out.resolve() and path.is_file() and not path.is_symlink(),
                'Retention cannot touch outside/currently missing evidence')
    require(previous != replacement and previous.name.startswith('epoch_') and previous.name.endswith('_val.npz'),
            'Only a superseded epoch score file can be retired')
    metric = json.loads(committed_metric.read_text())
    require(metric['retained_candidate_predictions'] == replacement.name and
            metric['validation_predictions_sha256'] == sha(replacement), 'Replacement is not committed and authenticated')
    ledger = out/('RETIRE_'+previous.stem+'_after_'+str(metric['epoch'])+'.json')
    record = {'policy': POLICY, 'retired_file': previous.name, 'retired_sha256': sha(previous),
              'retired_bytes': previous.stat().st_size, 'replacement_file': replacement.name,
              'replacement_sha256': sha(replacement), 'committed_metric': committed_metric.name,
              'committed_metric_sha256': sha(committed_metric),
              'reason': 'Superseded best validation; original checkpoint and per-query ranks retained',
              'scope': 'Only this newly created amended attempt; previous attempts not modified'}
    write_json(ledger, record)
    previous.unlink()


def rank_arrays(prediction):
    return {name: prediction[name] for name in
            ('query_indices', 'offsets', 'cutoff_t', 'mrr_per_query', 'sigmoid_mrr_per_query')}


def retire_epoch_checkpoints(out, records, best_epoch):
    """Keep latest two committed epochs plus the best; never touch an old attempt.

    Each retirement is preceded by a durable hash ledger. Original checkpoint
    SHA receipts remain, including for retired files. Latest epochs and selected
    best are checked before any material is retired.
    """
    out = Path(out)
    marker = json.loads((out/'RETENTION_POLICY.json').read_text())
    require(marker['policy'] == POLICY and marker['attempt'] == str(out.resolve()), 'Wrong checkpoint retention owner')
    require(records and [int(r['epoch']) for r in records] == list(range(1, len(records)+1)),
            'Checkpoint retention requires contiguous committed metrics')
    latest = len(records); keep = {latest, max(1, latest-1), int(best_epoch)}
    for epoch in keep:
        path = out/f'epoch_{epoch:02d}.pt'
        require(path.is_file() and not path.is_symlink() and sha(path) == records[epoch-1]['checkpoint_sha256'],
                'A protected recovery/best checkpoint is absent or changed')
    for record in records:
        epoch = int(record['epoch']); path = out/f'epoch_{epoch:02d}.pt'
        if epoch in keep or not path.exists():
            continue
        require(path.parent.resolve() == out.resolve() and path.is_file() and not path.is_symlink(),
                'Checkpoint retirement cannot cross an attempt boundary')
        metric = out/f'epoch_{epoch:02d}_METRICS.json'
        require(json.loads(metric.read_text()) == record and sha(path) == record['checkpoint_sha256'],
                'Checkpoint is not committed/authenticated')
        receipt = Path(str(path)+'.sha256.json')
        require(json.loads(receipt.read_text())['sha256'] == sha(path), 'Checkpoint receipt changed')
        ledger = out/f'RETIRE_epoch_{epoch:02d}_checkpoint_after_{latest}.json'
        value = {'policy': POLICY, 'retired_file': path.name, 'retired_sha256': sha(path),
            'retired_bytes': path.stat().st_size, 'committed_metric': metric.name,
            'committed_metric_sha256': sha(metric), 'checkpoint_receipt_sha256': sha(receipt),
            'kept_epochs': sorted(keep), 'latest_committed_epoch': latest,
            'reason': 'Outside latest two committed recovery epochs and global best validation epoch',
            'scope': 'Only this new attempt; old attempts never modified'}
        if ledger.exists():
            require(json.loads(ledger.read_text()) == value, 'Existing retirement ledger differs')
        else:
            write_json(ledger, value)
        path.unlink()


def verify_retired_checkpoint(out, record):
    """A missing historical checkpoint is legal only with its sealed retirement."""
    out = Path(out); epoch = int(record['epoch']); path = out/f'epoch_{epoch:02d}.pt'
    require(not path.exists(), 'Retired checkpoint verification called for present file')
    receipt = Path(str(path)+'.sha256.json')
    require(receipt.is_file() and not receipt.is_symlink(), 'Missing retired checkpoint receipt')
    require(json.loads(receipt.read_text())['sha256'] == record['checkpoint_sha256'], 'Retired receipt changed')
    ledgers = list(out.glob(f'RETIRE_epoch_{epoch:02d}_checkpoint_after_*.json'))
    require(len(ledgers) == 1, 'Missing or ambiguous checkpoint retirement ledger')
    value = json.loads(ledgers[0].read_text())
    metric = out/f'epoch_{epoch:02d}_METRICS.json'
    require(value['policy'] == POLICY and value['retired_file'] == path.name and
            value['retired_sha256'] == record['checkpoint_sha256'] and
            value['committed_metric_sha256'] == sha(metric) and
            value['checkpoint_receipt_sha256'] == sha(receipt) and
            epoch not in value['kept_epochs'], 'Retired checkpoint evidence changed')
    return value


def resume_best_scores(previous, record):
    """Resolve before/after-final-rename crash states without regenerating rows."""
    previous = Path(previous)
    expected_name = f'epoch_{int(record["epoch"]):02d}_val.npz'
    require(record['retained_candidate_predictions'] == expected_name, 'Invalid retained score identity')
    candidates = [previous/expected_name, previous/'val_predictions.npz']
    present = [p for p in candidates if p.exists()]
    require(present, 'Latest best validation scores missing; recovery cannot silently regenerate them')
    for path in present:
        require(path.is_file() and not path.is_symlink() and path.parent.resolve() == previous.resolve(),
                'Best score source must be a regular file in the prior attempt')
        require(sha(path) == record['validation_predictions_sha256'], 'Best validation score hash changed')
    return present[0]


def _array_digest(arrays):
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        value = np.ascontiguousarray(value)
        require(not value.dtype.hasobject, 'Shared metadata cannot contain objects')
        digest.update(name.encode()); digest.update(value.dtype.str.encode())
        digest.update(json.dumps(value.shape).encode()); digest.update(value.tobytes())
    return digest.hexdigest()


class SharedFeatures:
    """Authenticated deterministic history inputs from the baseline evaluator.

    Only required fields are decompressed, not thirteen baseline score arrays.
    In-memory tiny engineering fixtures may also be supplied; their canonical
    array hash is explicitly distinct from a file SHA256.
    """
    REQUIRED = ('query_indices', 'query_src', 'query_dst', 'query_t', 'offsets',
                'masses', 'available', 'history_stop_hour')

    def __init__(self, source):
        if isinstance(source, dict):
            self.arrays = {k: np.asarray(v) for k, v in source.items()}
            self.digest = _array_digest(self.arrays)
            self.digest_kind = 'canonical_arrays_sha256'
        else:
            path = Path(source)
            require(path.is_file() and not path.is_symlink(), 'Missing regular shared-feature source')
            self.digest = sha(path); self.digest_kind = 'file_sha256'
            with np.load(path, allow_pickle=False) as archive:
                destination = 'candidate_dst' if 'candidate_dst' in archive else 'dst'
                names = list(self.REQUIRED)+[destination]
                names += [k for k in ('cutoff_t', 'entropy', 'pair_count') if k in archive]
                require(all(k in archive for k in names), 'Shared feature fields missing')
                self.arrays = {k: archive[k] for k in names}
        a = self.arrays
        require(all(k in a for k in self.REQUIRED), 'Shared feature fields missing')
        if 'candidate_dst' not in a:
            require('dst' in a, 'Shared candidate identities missing')
            a['candidate_dst'] = a['dst']
        q, offsets = a['query_indices'], a['offsets']
        require(q.ndim == 1 and q.dtype.kind in 'iu' and len(q) > 0 and np.all(np.diff(q) > 0),
                'Shared queries must be strictly increasing canonical integer rows')
        require(offsets.shape == (len(q)+1,) and offsets.dtype.kind in 'iu' and offsets[0] == 0
                and np.all(np.diff(offsets) > 1), 'Malformed shared candidate offsets')
        n = int(offsets[-1])
        require(a['candidate_dst'].shape == (n,) and a['candidate_dst'].dtype.kind in 'iu',
                'Malformed shared candidate identities')
        require(a['masses'].shape == (n, 3) and np.isfinite(a['masses']).all() and
                np.all(a['masses'] >= -1e-12) and np.all(a['masses'] <= 1+1e-12) and
                np.allclose(a['masses'].sum(1), 1., atol=1e-12, rtol=0), 'Invalid shared clock masses')
        require(a['available'].shape == (n,) and a['available'].dtype.kind == 'b' and
                a['history_stop_hour'].shape == (n,) and a['history_stop_hour'].dtype.kind in 'iu',
                'Malformed shared availability/cutoffs')
        for field in ('query_src', 'query_dst', 'query_t'):
            require(a[field].shape == q.shape and a[field].dtype.kind in 'iu', 'Malformed shared query field '+field)
        for value in a.values():
            value.setflags(write=False)

    def batch(self, begin, end, src, dst, query_t, sizes, cutoff, data):
        return self.rows(np.arange(begin, end, dtype=np.int64), src, dst, query_t, sizes, cutoff, data)

    def rows(self, rows, src, dst, query_t, sizes, cutoff, data):
        a = self.arrays
        rows = np.asarray(rows, np.int64)
        require(rows.ndim == 1 and len(rows) > 0 and np.all(np.diff(rows) > 0), 'Invalid selected query rows')
        left = int(np.searchsorted(a['query_indices'], rows[0])); right = left+len(rows)
        require(0 <= left < right <= len(a['query_indices']), 'Shared feature window does not cover query')
        query_slice = slice(left, right)
        require(np.array_equal(a['query_indices'][query_slice], rows), 'Shared query order changed')
        for key, actual in (('query_src',data['src'][rows]), ('query_dst',data['dst'][rows]),
                            ('query_t',data['t'][rows])):
            require(np.array_equal(a[key][query_slice], actual), 'Shared query identity differs: '+key)
        start, stop = map(int, a['offsets'][[left, right]])
        sl = slice(start, stop)
        require(np.array_equal(np.diff(a['offsets'][left:right+1]), sizes) and
                np.array_equal(a['candidate_dst'][sl], dst), 'Shared official candidate order changed')
        require(np.array_equal(src, np.repeat(a['query_src'][query_slice], sizes)) and
                np.array_equal(query_t, np.repeat(a['query_t'][query_slice], sizes)), 'Expanded shared query identity differs')
        require(np.all(a['history_stop_hour'][sl] == int(cutoff)//3600), 'Shared history hour differs from causal cutoff')
        if 'cutoff_t' in a:
            require(np.all(a['cutoff_t'][query_slice] == cutoff), 'Shared batch cutoff changed')
        return {name: a[name][sl] for name in ('masses','available')}


def shared_source(value):
    return value if value is None or isinstance(value, SharedFeatures) else SharedFeatures(value)
