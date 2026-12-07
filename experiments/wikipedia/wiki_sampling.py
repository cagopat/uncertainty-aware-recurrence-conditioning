"""Score-independent query sampling; never drops observed history events.

Only integer row identities and the declared split boundaries determine the
sample. No scores, event attributes, frequencies or future outcomes are used.
"""
import hashlib
import json
from pathlib import Path
import numpy as np


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def selected_queries(data, spec, split):
    require(split in ('val', 'test'), 'Unknown sampled split')
    metadata = data.get('metadata', data.get('meta'))
    start, stop = map(int, metadata['split_bounds'][split])
    config = spec.get('sampling')
    if config is None:  # Legacy, handwritten engineering fixtures only.
        return np.arange(start, stop, dtype=np.int64)
    require(config['method'] == 'uniform_without_replacement', 'Changed query-sampling method')
    count = int(config[split+'_queries'])
    require(0 < count <= stop-start, 'Requested sample exceeds split; do not silently reduce it')
    seed = np.random.SeedSequence([int(config['seed']), 0 if split == 'val' else 1])
    rng = np.random.Generator(np.random.PCG64(seed))
    return np.sort(rng.choice(stop-start, size=count, replace=False).astype(np.int64)+start)


def array_sha(value):
    return hashlib.sha256(np.asarray(value, dtype='<i8').tobytes()).hexdigest()


def sampling_report(data, spec):
    metadata = data.get('metadata', data.get('meta'))
    report = {'method': 'uniform_without_replacement', 'configuration': spec['sampling'],
              'selection_uses_scores_or_features': False, 'history_events_thinned': False,
              'official_negatives_thinned': False, 'full_benchmark_result': False, 'splits': {}}
    for split in ('val', 'test'):
        start, stop = map(int, metadata['split_bounds'][split])
        q = selected_queries(data, spec, split)
        negative = data['negatives'][split]
        require(np.array_equal(negative['query_indices'], np.arange(start, stop)), 'Official query index changed')
        digest = hashlib.sha256(); counts = []
        for row in q:
            a, b = map(int, negative['offsets'][row-start:row-start+2])
            destinations = np.concatenate(([data['dst'][row]], negative['dst'][a:b])).astype('<i8')
            digest.update(np.asarray([row, data['src'][row], data['t'][row], len(destinations)], dtype='<i8').tobytes())
            digest.update(destinations.tobytes()); counts.append(len(destinations))
        report['splits'][split] = {'population_queries': stop-start, 'scored_queries': len(q),
            'inclusion_probability': len(q)/(stop-start), 'query_indices': q.tolist(),
            'query_indices_sha256': array_sha(q), 'ordered_candidates_sha256': digest.hexdigest(),
            'candidate_rows': int(sum(counts)), 'history_events_ingested': stop-start,
            'split_start': start, 'split_stop': stop}
    report['sample_identity_sha256'] = hashlib.sha256(json.dumps(report, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    return report


def verify_sampling(data_dir, data, spec):
    """Scientific workers require the pre-fit sealed, exact sample identities."""
    if 'sampling' not in spec:
        return None
    path = Path(data_dir)/'SAMPLE_PLAN.json'
    require(path.is_file() and not path.is_symlink(), 'Missing sealed SAMPLE_PLAN.json; restore sampling stage')
    recorded = json.loads(path.read_text(encoding='utf-8'))
    actual = sampling_report(data, spec)
    require(recorded == actual, 'Sealed query sample or official candidate identity changed')
    return actual['sample_identity_sha256']
