"""User-run inexpensive streaming-ranking baselines, not neural experiments.

Fitting and validation are separated from final test evaluation so the session
can seal all model selections before exposing any test scores.
"""
import json
import importlib.metadata
from pathlib import Path
import platform
import time
import warnings

import numpy as np

from wiki_clock import StreamingClock, logistic_features, FEATURE_NAMES
from wiki_data import load_data, iter_batches, training_negatives, official_imports, write_json, require, sha
from wiki_sampling import selected_queries, verify_sampling, array_sha

BASELINES = ('frequency', 'frequency7d', 'recency', 'popularity', 'edgebank', 'edgebank7d',
             'stationary', 'daily', 'weekly', 'soft', 'hard', 'equal', 'history_logistic')


def baseline_runtime():
    return {'python': platform.python_version(), 'numpy': np.__version__,
            'scipy': importlib.metadata.version('scipy'),
            'scikit_learn': importlib.metadata.version('scikit-learn'),
            'compute': 'CPU; no neural model constructed'}


def reciprocal_rank(scores):
    """Released TGB average-tie rank and float32 reciprocal convention."""
    values = np.asarray(scores)
    require(values.ndim == 1 and len(values) > 1 and np.isfinite(values).all(), 'Invalid score row')
    rank = np.float32(1 + .5 * (np.sum(values[1:] > values[0]) + np.sum(values[1:] >= values[0])))
    return float(np.float32(1.) / rank)


def _batch_size(spec):
    return int(spec.get('training', {}).get('batch_size', 200))


def _seed(spec):
    if 'logistic_seed' in spec.get('baselines', {}):
        return int(spec['baselines']['logistic_seed'])
    value = spec.get('seeds', spec.get('training', {}).get('seeds', [1101, 1102, 1103, 1104, 1105]))
    return int(value[0])


def _clock_start(data, spec):
    return StreamingClock(spec, int(data['t'][0]))


def fit_history_logistic(data, spec):
    """One fixed C=1 logistic fit; no validation/test labels influence fitting."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    clock = _clock_start(data, spec)
    negative = training_negatives(data, _seed(spec), epoch=1)
    rows, labels = [], []
    for start, stop in iter_batches(data, 0, data['meta']['train_end'], _batch_size(spec)):
        s = np.concatenate([data['src'][start:stop]]*2)
        d = np.concatenate([data['dst'][start:stop], negative[start:stop]])
        t = np.concatenate([data['t'][start:stop]]*2)
        feature = clock.features(s, d, t, int(data['t'][start]))
        rows.append(logistic_features(feature))
        labels.extend([1]*(stop-start) + [0]*(stop-start))
        clock.observe(data['src'][start:stop], data['dst'][start:stop], data['t'][start:stop])
    x = np.concatenate(rows)
    y = np.asarray(labels, np.int64)
    require(np.isfinite(x).all(), 'Nonfinite training history features')
    mean = x.mean(0)
    scale = x.std(0)
    scale = np.where(scale > 1e-12, scale, 1.)
    baseline_spec = spec.get('baselines', {})
    penalty_C = float(baseline_spec.get('logistic_C', 1.))
    max_iter = int(baseline_spec.get('logistic_max_iter', 2000))
    require(penalty_C > 0 and max_iter > 0, 'Invalid locked logistic configuration')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        estimator = LogisticRegression(C=penalty_C, solver='lbfgs', max_iter=max_iter, tol=1e-8,
                                       fit_intercept=True, random_state=_seed(spec))
        estimator.fit((x-mean)/scale, y)
    convergence = [str(item.message) for item in caught if issubclass(item.category, ConvergenceWarning)]
    require(not convergence, 'Logistic fit failed convergence: ' + '; '.join(convergence))
    result = {'features': list(FEATURE_NAMES), 'mean': mean.tolist(), 'scale': scale.tolist(),
              'coefficient': estimator.coef_[0].tolist(), 'intercept': float(estimator.intercept_[0]),
              'C': penalty_C, 'solver': 'lbfgs', 'max_iter': max_iter, 'tolerance': 1e-8,
              'iterations': int(estimator.n_iter_[0]), 'training_examples': len(y),
              'training_negatives_seed': _seed(spec), 'training_negative_epoch': 1,
              'validation_used_for_fitting': False, 'test_used_for_fitting': False,
              'score_interpretation': 'Sampled-negative discrimination score, not calibrated edit occurrence probability',
              'train_negative_sha256': __import__('hashlib').sha256(negative.tobytes()).hexdigest()}
    return result


def logistic_score(features, fitted):
    require(fitted['features'] == list(FEATURE_NAMES), 'History feature definition changed')
    x = logistic_features(features)
    score = ((x-np.asarray(fitted['mean']))/np.asarray(fitted['scale'])) @ np.asarray(fitted['coefficient'])
    return score + float(fitted['intercept'])


def _evaluate(data, spec, split, fitted):
    require(split in ('val', 'test'), 'Unknown baseline split')
    start, end = data['meta']['split_bounds'][split]
    clock = _clock_start(data, spec)
    # Train and (for test) validation events can update a nonparametric history;
    # no coefficients are changed and no validation/test targets are optimized.
    for a, b in iter_batches(data, 0, start, _batch_size(spec)):
        clock.observe(data['src'][a:b], data['dst'][a:b], data['t'][a:b])
    negative = data['negatives'][split]
    require(np.array_equal(negative['query_indices'], np.arange(start, end)),
            'Official source query coverage/order changed')
    selection = selected_queries(data, spec, split)
    scores = {name: [] for name in BASELINES}
    rr = {name: [] for name in BASELINES}
    fields = {name: [] for name in ('masses', 'available', 'entropy', 'opportunities', 'pair_count',
                                   'unseen_pair', 'history_stop_hour')}
    destinations, offsets, cutoffs = [], [0], []
    for a, b in iter_batches(data, start, end, _batch_size(spec)):
        lo, hi = np.searchsorted(selection, [a,b])
        for row in selection[lo:hi]:
            q = row-start
            left, right = negative['offsets'][q:q+2]
            dst = np.concatenate(([data['dst'][row]], negative['dst'][left:right])).astype(np.int64)
            src = np.full(len(dst), data['src'][row], np.int64)
            timestamp = np.full(len(dst), data['t'][row], np.int64)
            feature = clock.features(src, dst, timestamp, int(data['t'][a]))
            feature['history_logistic'] = logistic_score(feature, fitted)
            for name in BASELINES:
                value = np.asarray(feature[name], np.float64)
                require(value.shape == dst.shape and np.isfinite(value).all(), 'Malformed baseline ' + name)
                scores[name].append(value)
                rr[name].append(reciprocal_rank(value))
            for name in fields:
                fields[name].append(feature[name])
            destinations.append(dst)
            offsets.append(offsets[-1]+len(dst))
            cutoffs.append(int(data['t'][a]))
        clock.observe(data['src'][a:b], data['dst'][a:b], data['t'][a:b])
        if (a-start)//_batch_size(spec) % 25 == 0 or b == end:
            print(json.dumps({'event': 'baseline_evaluation', 'split': split,
                              'scored_queries': len(offsets)-1, 'total_scored': len(selection),
                              'history_events': b-start, 'total_history_events': end-start}), flush=True)
    arrays = {'query_indices': selection,
              'query_src': data['src'][selection], 'query_dst': data['dst'][selection],
              'query_t': data['t'][selection], 'offsets': np.asarray(offsets, np.int64),
              'cutoff_t': np.asarray(cutoffs, np.int64),
              'dst': np.concatenate(destinations)}
    for name in BASELINES:
        arrays['scores_' + name] = np.concatenate(scores[name])
        arrays['mrr_' + name] = np.asarray(rr[name], np.float64)
    for name in fields:
        arrays[name] = np.concatenate(fields[name], axis=0)
    # Exact comparator spot parity: every baseline's first and last scored row
    # goes through the supplied official evaluator rather than a local formula.
    evaluator = official_imports()[2].Evaluator('tgbl-wiki')
    for name in BASELINES:
        for q in (0, len(selection)-1):
            left, right = arrays['offsets'][q:q+2]
            value = arrays['scores_' + name][left:right]
            official = float(evaluator.eval({'y_pred_pos': value[:1], 'y_pred_neg': value[1:],
                                             'eval_metric': ['mrr']})['mrr'])
            require(official == arrays['mrr_' + name][q], 'Baseline reciprocal rank differs from TGB')
    positive_positions = arrays['offsets'][:-1]
    summary = {'split': split, 'queries': len(selection), 'population_queries': end-start,
               'selected_query_sha256': array_sha(selection), 'ingested_events': end-start,
               'history_events_thinned': False, 'official_negatives_thinned': False,
               'full_benchmark_result': False if 'sampling' in spec else None,
               'mrr': {name: float(arrays['mrr_' + name].mean()) for name in BASELINES},
               'candidate_placements': int(arrays['offsets'][-1]),
               'positive_query_clock_unavailable': int(np.sum(~arrays['available'][positive_positions])),
               'positive_query_unseen_pair': int(np.sum(arrays['unseen_pair'][positive_positions])),
               'positive_query_entropy_ge_0_5': int(np.sum(arrays['entropy'][positive_positions] >= .5)),
               'official_evaluator_spot_parity': True}
    return arrays, summary


def fit_baselines(data_dir, out, spec):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    data = load_data(data_dir)
    sample_identity = verify_sampling(data_dir, data, spec)
    fitted = fit_history_logistic(data, spec)
    write_json(out / 'LOGISTIC.json', fitted)
    arrays, summary = _evaluate(data, spec, 'val', fitted)
    np.savez_compressed(out / 'validation.npz', **arrays)
    report = {'stage': 'baseline_fit_and_validation', 'validation': summary,
              'runtime': baseline_runtime(),
              'sample_identity_sha256': sample_identity,
              'logistic_sha256': sha(out / 'LOGISTIC.json'),
              'validation_sha256': sha(out / 'validation.npz'),
              'test_scores_computed': False, 'hyperparameters_selected_on_validation': False,
              'elapsed_seconds': time.monotonic()-started}
    write_json(out / 'REPORT.json', report)
    return report


def evaluate_baselines(data_dir, fitdir, out, spec):
    out, fitdir = Path(out), Path(fitdir)
    out.mkdir(parents=True, exist_ok=True)
    fitted = json.loads((fitdir / 'LOGISTIC.json').read_text(encoding='utf-8'))
    fit_report = json.loads((fitdir / 'REPORT.json').read_text(encoding='utf-8'))
    require(fit_report['logistic_sha256'] == sha(fitdir / 'LOGISTIC.json'), 'Fitted baseline changed')
    data = load_data(data_dir)
    sample_identity = verify_sampling(data_dir, data, spec)
    started = time.monotonic()
    arrays, summary = _evaluate(data, spec, 'test', fitted)
    np.savez_compressed(out / 'test.npz', **arrays)
    report = {'stage': 'baseline_test', 'test': summary,
              'runtime': baseline_runtime(),
              'sample_identity_sha256': sample_identity,
              'logistic_sha256': sha(fitdir / 'LOGISTIC.json'), 'test_sha256': sha(out / 'test.npz'),
              'coefficients_refitted': False, 'elapsed_seconds': time.monotonic()-started}
    write_json(out / 'REPORT.json', report)
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('fit', 'evaluate'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--fit', type=Path)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text(encoding='utf-8'))
    if args.phase == 'fit':
        result = fit_baselines(args.data, args.output, spec)
    else:
        require(args.fit is not None, 'Test evaluation requires sealed fitted baseline path')
        result = evaluate_baselines(args.data, args.fit, args.output, spec)
    print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
