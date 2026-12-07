"""User-run Wikipedia source audit. Importing this module performs no I/O.

The official CSV parser, destination offset, integer timestamp conversion,
timestamp-quantile split and released evaluation candidates are retained.
No dataset is downloaded or inspected during package authoring.
"""
from contextlib import contextmanager
import hashlib
import importlib
import io
import json
from pathlib import Path, PurePosixPath
import pickle
import shutil
import stat
import sys
import tempfile
import urllib.request
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE_URL = ('https://object-arbutus.alliancecan.ca/swift/v1/'
              '14c95234f6cd4a21a47deafe20cce2a7/tgb/tgbl-wiki-v2.zip')
CSV_NAME = 'tgbl-wiki_edgelist_v2.csv'
NEGATIVE_NAMES = {'val': 'tgbl-wiki_val_ns_v2.pkl', 'test': 'tgbl-wiki_test_ns_v2.pkl'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b''):
            value.update(block)
    return value.hexdigest()


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8') as handle:
        json.dump(value, handle, sort_keys=True, indent=2, allow_nan=False)
        handle.write('\n')


def official_imports():
    root = ROOT / 'vendor_tgb'
    require((root / 'tgb/utils/pre_process.py').is_file(), 'Missing pinned TGB parser')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    parser = importlib.import_module('tgb.utils.pre_process')
    dataset = importlib.import_module('tgb.linkproppred.dataset')
    evaluator = importlib.import_module('tgb.linkproppred.evaluate')
    sampler = importlib.import_module('tgb.linkproppred.negative_sampler')
    for module in (parser, dataset, evaluator, sampler):
        require(Path(module.__file__).resolve().is_relative_to(root.resolve()),
                'TGB namespace collision: ' + str(module.__file__))
    return parser, dataset, evaluator, sampler


def download_source(destination, url=SOURCE_URL, max_bytes=2 * 1024**3):
    """Explicitly called by the notebook; preserve complete or partial bytes."""
    destination = Path(destination)
    require(url == SOURCE_URL, 'Source URL changed; review a source amendment')
    require(not destination.exists(), 'Source already exists; verify/reuse it, never overwrite it')
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + '.partial')
    require(not partial.exists(), 'Preserve and inspect the existing partial download')
    request = urllib.request.Request(url, headers={'User-Agent': 'TGB-Wikipedia-reproducibility/1.0'})
    digest = hashlib.sha256()
    with urllib.request.urlopen(request, timeout=120) as response, partial.open('xb') as target:
        require(response.geturl().startswith('https://'), 'Non-HTTPS redirect forbidden')
        size = 0
        for block in iter(lambda: response.read(1024**2), b''):
            size += len(block)
            require(size <= max_bytes, 'Source download exceeded the reviewed size cap')
            digest.update(block)
            target.write(block)
    partial.rename(destination)
    receipt = {'url': url, 'bytes': size, 'sha256': digest.hexdigest(),
               'publisher_checksum_available': False,
               'checksum_scope': 'Local acquisition fingerprint, not a publisher-authenticated checksum'}
    write_json(Path(str(destination) + '.sha256.json'), receipt)
    return receipt


def safe_zip_member(info):
    path = PurePosixPath(info.filename)
    require(info.filename and not path.is_absolute() and '..' not in path.parts
            and '\\' not in info.filename and '\x00' not in info.filename,
            'Unsafe ZIP member: ' + info.filename)
    require(not stat.S_ISLNK(info.external_attr >> 16), 'ZIP symlink forbidden')
    require(not info.flag_bits & 1, 'Encrypted ZIP member forbidden')


class RestrictedNumpyUnpickler(pickle.Unpickler):
    """Only numeric NumPy reconstruction; never import arbitrary pickle globals."""
    ALLOWED = {
        ('numpy', 'ndarray'), ('numpy', 'dtype'),
        ('numpy.core.multiarray', '_reconstruct'), ('numpy._core.multiarray', '_reconstruct'),
        ('numpy.core.multiarray', 'scalar'), ('numpy._core.multiarray', 'scalar'),
        ('numpy.core.numeric', '_frombuffer'), ('numpy._core.numeric', '_frombuffer'),
    }

    def find_class(self, module, name):
        require((module, name) in self.ALLOWED,
                f'Unsupported pickle global {module}.{name}; do not use unrestricted loading')
        return getattr(importlib.import_module(module), name)


def restricted_load(handle):
    value = RestrictedNumpyUnpickler(handle).load()
    require(isinstance(value, dict), 'Official negative file must contain a dictionary')
    return value


def exact_integer_array(value, label, ndim=1):
    result = np.asarray(value)
    require(result.ndim == ndim and result.dtype.kind in 'iuf', label + ': numeric shape/dtype invalid')
    require(np.isfinite(result).all(), label + ': nonfinite numbers')
    require(np.all(result >= 0) and np.all(result <= np.iinfo(np.int64).max),
            label + ': invalid integer range')
    require(np.equal(result, np.floor(result)).all(), label + ': nonintegral values')
    converted = result.astype(np.int64)
    require(np.equal(converted, result).all(), label + ': conversion changed numbers')
    return converted


@contextmanager
def source_files(source, scratch, spec):
    """Resolve exact official member basenames, without altering the source."""
    source, scratch = Path(source), Path(scratch)
    require(source.exists() and not source.is_symlink(), 'Missing or symlink source')
    wanted = [CSV_NAME, *NEGATIVE_NAMES.values()]
    inventory, selected = [], {}
    cap = int(spec.get('data', {}).get('max_uncompressed_bytes', 4 * 1024**3))
    if source.is_file():
        require(source.suffix.lower() == '.zip', 'Select the official ZIP or its expanded directory')
        require(source.stat().st_size <= int(spec.get('data', {}).get('max_source_bytes', 2 * 1024**3)),
                'Source archive byte cap exceeded')
        with zipfile.ZipFile(source) as archive:
            entries = archive.infolist()
            require(len(entries) < 10000 and len({e.filename for e in entries}) == len(entries),
                    'Duplicate or excessive ZIP member inventory')
            require(sum(e.file_size for e in entries) <= cap, 'ZIP uncompressed cap exceeded')
            for entry in entries:
                safe_zip_member(entry)
                inventory.append({'name': entry.filename, 'bytes': entry.file_size, 'crc32': entry.CRC})
            require(archive.testzip() is None, 'Source ZIP CRC integrity failed')
            for name in wanted:
                found = [e for e in entries if not e.is_dir() and PurePosixPath(e.filename).name == name]
                require(len(found) == 1, f'Expected exactly one {name}; found {len(found)}')
                destination = scratch / name
                with archive.open(found[0]) as src, destination.open('xb') as dst:
                    shutil.copyfileobj(src, dst)
                selected[name] = destination
        receipt = {'path': str(source.resolve()), 'bytes': source.stat().st_size,
                   'sha256': sha(source), 'zip_crc_verified': True, 'inventory': inventory}
    else:
        require(source.is_dir(), 'Unsupported source')
        for name in wanted:
            found = list(source.rglob(name))
            require(len(found) == 1 and found[0].is_file() and not found[0].is_symlink(),
                    f'Expected one regular {name} under the exact selected directory')
            require(not any(p.is_symlink() for p in found[0].parents if p.is_relative_to(source)),
                    'Symlink directory in source')
            selected[name] = found[0]
            inventory.append({'name': str(found[0].relative_to(source)), 'bytes': found[0].stat().st_size})
        require(sum(item['bytes'] for item in inventory) <= cap, 'Expanded source cap exceeded')
        receipt = {'path': str(source.resolve()), 'zip_crc_verified': None, 'inventory': inventory}
    receipt['selected_members'] = {name: {'bytes': path.stat().st_size, 'sha256': sha(path)}
                                   for name, path in selected.items()}
    yield selected, receipt


def _negative_csr(path, arrays, start, stop, split, sampler_module, cap):
    with Path(path).open('rb') as handle:
        mapping = restricted_load(handle)
    expected, used = [], set()
    offsets, values, duplicate_rows = [0], [], 0
    destination_universe = set(map(int, np.unique(arrays['dst'])))
    # Bind safely loaded objects to the released query method; its unsafe
    # load_eval_set is intentionally not called.
    sampler = sampler_module.NegativeEdgeSampler('tgbl-wiki')
    sampler.eval_set[split] = mapping
    for begin in range(start, stop, 1024):
        end = min(begin + 1024, stop)
        public = sampler.query_batch(arrays['src'][begin:end], arrays['dst'][begin:end],
                                     arrays['t'][begin:end], split_mode=split)
        for row, reference in zip(range(begin, end), public):
            key = tuple(int(arrays[name][row]) for name in ('src', 'dst', 't'))
            require(key in mapping, 'Official candidate coverage missing at ' + str(key))
            negative = exact_integer_array(mapping[key], f'{split} negatives for {key}')
            require(len(negative) > 0, 'Empty official candidate list')
            require(all(int(d) in destination_universe for d in negative), 'Negative outside page universe')
            require(not np.any(negative == key[1]), 'Official negative list includes its positive page')
            require(np.array_equal(negative, np.asarray(reference, np.int64)),
                    'Candidate conversion disagrees with released TGB query method')
            duplicate_rows += int(len(np.unique(negative)) != len(negative))
            values.append(negative)
            offsets.append(offsets[-1] + len(negative))
            require(offsets[-1] <= cap, 'Official candidate placements exceed the audit cap; do not thin')
            expected.append(row)
            used.add(key)
    result = {'query_indices': np.asarray(expected, np.int64),
              'offsets': np.asarray(offsets, np.int64), 'dst': np.concatenate(values)}
    report = {'queries': len(expected), 'negative_placements': int(offsets[-1]),
              'unique_query_keys': len(used), 'file_keys': len(mapping),
              'unused_file_keys': len(set(mapping) - used),
              'candidate_lists_with_duplicates': duplicate_rows,
              'released_query_method_exact_parity': True, 'list_order_preserved': True}
    return result, report


def audit(source, out, spec):
    """All-row, no-model audit; user runs this in Colab before approval/freeze."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parser, dataset_module, evaluator_module, sampler_module = official_imports()
    with tempfile.TemporaryDirectory(prefix='wiki_source_') as scratch:
        with source_files(source, scratch, spec) as (files, receipt):
            frame, edge, _ = parser.load_edgelist_wiki(str(files[CSV_NAME]))
            src = exact_integer_array(frame['u'].to_numpy(), 'official user IDs')
            dst = exact_integer_array(frame['i'].to_numpy(), 'official page IDs')
            raw_t = np.asarray(frame['ts'])
            require(raw_t.ndim == 1 and raw_t.dtype.kind in 'iuf' and np.isfinite(raw_t).all()
                    and np.min(raw_t) >= 0, 'Invalid official timestamp values')
            # This is exactly LinkPropPredDataset.pre_process, not a new binning.
            t = raw_t.astype(np.int64)
            require(np.all(np.diff(t) >= 0), 'Official CSV is not chronological; do not reorder silently')
            edge = np.asarray(edge)
            require(edge.ndim == 2 and len(edge) == len(t) and edge.dtype.kind in 'iuf'
                    and np.isfinite(edge).all(), 'Invalid historical text features')
            bounds = spec.get('data', {})
            require(0 < len(t) <= int(bounds.get('max_events', 250000)), 'Full dataset event cap exceeded')
            nodes = int(max(src.max(), dst.max())) + 1
            require(nodes <= int(bounds.get('max_nodes', 50000)), 'Node allocation cap exceeded')
            require(len(t) == int(bounds.get('expected_events', 157474)),
                    'Wikipedia version/event count differs from the declared dataset; stop for source review')
            require(len(np.unique(np.concatenate((src, dst)))) == int(bounds.get('expected_nodes', 9227)),
                    'Wikipedia node count differs from the declared dataset; stop for source review')
            require(0 < edge.shape[1] <= int(bounds.get('max_message_dim', 2048)), 'Feature width cap exceeded')
            require(set(map(int, src)).isdisjoint(map(int, dst)), 'Wikipedia bipartite IDs overlap')
            require(len(np.unique(dst)) > 1, 'Too few pages for training negative sampling')
            full = {'timestamps': t}
            instance = dataset_module.LinkPropPredDataset.__new__(dataset_module.LinkPropPredDataset)
            train, val, test = instance.generate_splits(full, val_ratio=.15, test_ratio=.15)
            train_end, val_end = int(train.sum()), int(train.sum() + val.sum())
            require(train_end > 0 and val.sum() > 0 and test.sum() > 0, 'Empty official split')
            for mask, a, b in ((train, 0, train_end), (val, train_end, val_end), (test, val_end, len(t))):
                require(np.array_equal(np.flatnonzero(mask), np.arange(a, b)), 'Noncontiguous official split')
            q70, q85 = np.quantile(t, [.70, .85])
            require(np.array_equal(train, t <= q70) and np.array_equal(val, (t > q70) & (t <= q85))
                    and np.array_equal(test, t > q85), 'Split implementation parity failed')
            arrays = {'src': src, 'dst': dst, 't': t, 'msg': edge.astype(np.float32)}
            require(np.isfinite(arrays['msg']).all(), 'Text features overflowed float32')
            np.savez_compressed(out / 'events.npz', **arrays)
            negatives = {}
            for name, start, stop in (('val', train_end, val_end), ('test', val_end, len(t))):
                csr, negatives[name] = _negative_csr(files[NEGATIVE_NAMES[name]], arrays, start, stop,
                    name, sampler_module, int(bounds.get('max_negative_placements', 30000000)))
                np.savez_compressed(out / ('negatives_' + name + '.npz'), **csr)
            evaluator = evaluator_module.Evaluator('tgbl-wiki')
            tie = evaluator.eval({'y_pred_pos': np.asarray([.5]), 'y_pred_neg': np.asarray([.5, .7, .2]),
                                  'eval_metric': ['mrr']})['mrr']
            require(abs(float(tie) - .4) < 1e-7, 'Official evaluator tie convention changed')
            hours = t // 3600
            train_hours = np.unique(hours[:train_end])
            first_complete_hour = int((t[0] + 3599) // 3600)
            completed_train_hours = max(0, int(hours[train_end-1]) - first_complete_hour)
            # Descriptive training-only availability counts at the actual
            # pre-batch information boundary, not future full-edge lifetimes.
            pair_counts, training_count_groups = {}, {'zero': 0, 'one': 0, 'two_or_more': 0}
            for begin, end in iter_batches(arrays, 0, train_end,
                                          int(spec.get('training', {}).get('batch_size', 200))):
                for s, d in zip(src[begin:end], dst[begin:end]):
                    count = pair_counts.get((int(s), int(d)), 0)
                    training_count_groups['zero' if count == 0 else ('one' if count == 1 else 'two_or_more')] += 1
                for s, d in zip(src[begin:end], dst[begin:end]):
                    key = int(s), int(d)
                    pair_counts[key] = pair_counts.get(key, 0) + 1
            metadata = {
                'dataset': 'tgbl-wiki-v2', 'api_name': 'tgbl-wiki', 'total_events': len(t),
                'train_end': train_end, 'val_end': val_end, 'num_nodes': nodes,
                'unique_users': int(len(np.unique(src))), 'unique_pages': int(len(np.unique(dst))),
                'message_dim': int(edge.shape[1]), 'message_storage_dtype': 'float32',
                'timestamp_dtype': 'int64', 'fractional_timestamps_cast_by_official_policy': int(np.sum(raw_t != t)),
                'split_bounds': {'train': [0, train_end], 'val': [train_end, val_end], 'test': [val_end, len(t)]},
                'quantile_cutoffs': [float(q70), float(q85)], 'first_timestamp': int(t[0]),
                'last_timestamp': int(t[-1]), 'duration_seconds': int(t[-1]-t[0]),
                'unique_timestamps': int(len(np.unique(t))),
                'training_completed_hours': completed_train_hours,
                'training_empty_completed_hours': int(max(0, completed_train_hours - np.sum(
                    (train_hours >= first_complete_hour) & (train_hours < hours[train_end-1])))),
                'training_positive_own_history_prebatch_counts': training_count_groups,
                'training_week_equivalents': float((t[train_end-1]-t[0])/(7*86400)),
                'empty_hours_interpretation': 'No recorded edits, not authenticated observation outages',
                'calendar_origin': 'Numeric source timestamps only; no authenticated weekday names assumed',
                'current_edge_features_used_at_prediction': False,
                'negative_reports': negatives,
                'official_split_parity': True, 'evaluator_tie_fixture_mrr': float(tie),
                'parser_sha256': sha(parser.__file__), 'split_source_sha256': sha(dataset_module.__file__),
                'evaluator_sha256': sha(evaluator_module.__file__), 'negative_sampler_sha256': sha(sampler_module.__file__),
                'source': receipt,
            }
            write_json(out / 'data.json', metadata)
            report = dict(metadata, audit_ready=True, models_executed=False, fitted_estimators=False,
                          scientific_freeze=False,
                          caution='One month and limited training cycles: daily/weekly benefit is a hypothesis, not assumed.')
            write_json(out / 'REPORT.json', report)
    return report


def load_data(path):
    path = Path(path)
    with np.load(path / 'events.npz', allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}
    meta = json.loads((path / 'data.json').read_text(encoding='utf-8'))
    require(len(data['t']) == meta['total_events'] and data['msg'].shape ==
            (meta['total_events'], meta['message_dim']), 'Audited event metadata differs')
    data['metadata'] = data['meta'] = meta
    data['negatives'] = {}
    for split in ('val', 'test'):
        with np.load(path / ('negatives_' + split + '.npz'), allow_pickle=False) as archive:
            data['negatives'][split] = {key: archive[key].copy() for key in archive.files}
    return data


def iter_batches(data, start, stop, batch_size):
    """Common batches never expose one timestamp to another query at that timestamp."""
    t = data['t']
    start, stop, batch_size = int(start), int(stop), int(batch_size)
    require(0 <= start <= stop <= len(t) and batch_size > 0, 'Invalid batch bounds')
    require(start == 0 or start == len(t) or t[start-1] < t[start], 'Batch start splits a timestamp tie')
    require(stop == len(t) or stop == 0 or t[stop-1] < t[stop], 'Batch stop splits a timestamp tie')
    while start < stop:
        end = min(stop, start + batch_size)
        while end < stop and t[end] == t[end-1]:
            end += 1
        yield start, end
        start = end


def training_negatives(data, seed, epoch=0):
    """Paired full-epoch schedule; candidate universe is the official page set."""
    pages = np.unique(data['dst'])
    positive = data['dst'][:int(data['meta']['train_end'])]
    rng = np.random.default_rng(int(seed) + 1_000_003 * int(epoch) + 90_000_001)
    chosen = pages[rng.integers(0, len(pages), size=len(positive))]
    collision = chosen == positive
    while collision.any():
        chosen[collision] = pages[rng.integers(0, len(pages), size=int(collision.sum()))]
        collision = chosen == positive
    return chosen


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['audit', 'download'])
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spec', type=Path)
    args = parser.parse_args()
    if args.phase == 'download':
        result = download_source(args.output)
    else:
        require(args.source is not None and args.spec is not None, 'Audit needs exact source and spec')
        result = audit(args.source, args.output, json.loads(args.spec.read_text(encoding='utf-8')))
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
