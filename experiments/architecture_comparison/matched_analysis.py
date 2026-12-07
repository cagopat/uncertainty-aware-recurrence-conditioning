"""Saved-score analysis. No predictions are generated on import."""
from __future__ import annotations
from pathlib import Path
import hashlib
import numpy as np
from matched_data import (ARMS, ARCHITECTURES, BLOCKS, CLOCKS, TIMES,
                          load_npz, read_json, require, sha, write_json)

DIRECT_METHODS = ('own_hard', 'own_soft', 'context_hard', 'context_soft', 'known_law_context_soft')


def auc(label, score):
    label, score = np.asarray(label).ravel(), np.asarray(score).ravel()
    positive = label == 1
    n_positive, n_negative = int(positive.sum()), int((~positive).sum())
    if not n_positive or not n_negative:
        return None
    order = np.argsort(score, kind='stable')
    sorted_score = score[order]
    starts = np.r_[0, np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1]
    stops = np.r_[starts[1:], len(order)]
    ranks = np.empty(len(order), float)
    for start, stop in zip(starts, stops):
        ranks[order[start:stop]] = (start + 1 + stop) / 2
    return float((ranks[positive].sum() - n_positive*(n_positive+1)/2) / (n_positive*n_negative))


def average_precision(label, score):
    """Threshold-group AP, giving exact ties one shared threshold."""
    label, score = np.asarray(label).ravel(), np.asarray(score).ravel()
    positives = int((label == 1).sum())
    if not positives:
        return None
    order = np.argsort(-score, kind='stable')
    sorted_score, sorted_label = score[order], label[order]
    stops = np.r_[np.flatnonzero(sorted_score[1:] != sorted_score[:-1]) + 1, len(order)]
    cumulative = np.cumsum(sorted_label == 1)
    true_positive = cumulative[stops - 1]
    increments = np.diff(np.r_[0, true_positive])
    return float(np.sum(increments / positives * true_positive / stops))


def finite_mean(values):
    values = [float(value) for value in values if value is not None]
    require(all(np.isfinite(values)), 'Nonfinite summary value')
    return float(np.mean(values)) if values else None


def metrics(label, probability):
    """Two-dimensional inputs average within-horizon ranking, never pooled AUC."""
    label, probability = np.asarray(label), np.asarray(probability, np.float64)
    require(label.shape == probability.shape and np.isin(label, [0, 1]).all(), 'Metric alignment/labels differ')
    require(np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1)), 'Invalid forecast probability')
    if not label.size:
        return dict(rows=0, brier=None, logloss=None, auc=None, ap=None, ranking_horizons_defined=0)
    clipped = np.clip(probability, 1e-7, 1-1e-7)
    labels = label[:, None] if label.ndim == 1 else label
    probabilities = probability[:, None] if probability.ndim == 1 else probability
    require(labels.ndim == 2, 'Metrics require vector or motif-by-horizon matrix')
    aucs = [auc(labels[:, i], probabilities[:, i]) for i in range(labels.shape[1])]
    aps = [average_precision(labels[:, i], probabilities[:, i]) for i in range(labels.shape[1])]
    return dict(rows=int(label.size), brier=float(np.mean((probability-label)**2)),
                logloss=float(-np.mean(label*np.log(clipped)+(1-label)*np.log1p(-clipped))),
                auc=finite_mean(aucs), ap=finite_mean(aps),
                ranking_horizons_defined=sum(value is not None for value in aucs))


def disagreement(posterior):
    posterior = np.asarray(posterior, np.float64)
    require(posterior.ndim == 2 and posterior.shape[1] == 6 and np.isfinite(posterior).all() and
            np.all(posterior >= 0) and np.allclose(posterior.sum(1), 1, atol=1e-10, rtol=0), 'Invalid posterior')
    targets = ((95 + np.arange(1, 9)[None, :]) % CLOCKS[:, :1] == CLOCKS[:, 1:]).astype(float)
    masses = np.column_stack((posterior[:, :2].sum(1), posterior[:, 2:].sum(1)))
    conditional = np.zeros((len(posterior), 2, 8))
    for index, columns in enumerate((slice(0, 2), slice(2, 6))):
        numerator = posterior[:, columns] @ targets[columns]
        np.divide(numerator, masses[:, index, None], out=conditional[:, index], where=masses[:, index, None] > 0)
    mean = np.sum(masses[..., None]*conditional, axis=1)
    return np.sum(masses[..., None]*(conditional-mean[:, None, :])**2, axis=1)


def strata(data):
    count = data['own'].sum(1)
    available = count >= 3
    median = np.full(len(count), np.nan)
    for index in np.flatnonzero(available):
        median[index] = np.median(np.diff(TIMES[data['own'][index]]))
    true_period = CLOCKS[data['clock_index'], 0]
    selected = np.asarray([2, 4])[np.argmax(data['masses'], axis=1)]
    one = dict(all=np.ones(len(count), bool), own_zero=count == 0,
               own_one=count == 1, own_two=count == 2, own_at_least_three=count >= 3,
               both_histories_empty=(count == 0) & ~data['neighbor'].any(1),
               median_unavailable=~available, median_available=available,
               median_correct=available & (median == true_period), median_wrong=available & (median != true_period),
               map_correct=selected == true_period, map_wrong=selected != true_period,
               true2_selected4=(true_period == 2) & (selected == 4),
               true4_selected2=(true_period == 4) & (selected == 2),
               entropy_at_least_half_bit=data['entropy'] >= .5,
               entropy_below_half_bit=data['entropy'] < .5,
               truly_shared=data['shared_indicator'], independently_drawn_neighbor=~data['shared_indicator'])
    result = {name: np.repeat(mask[:, None], 8, axis=1) for name, mask in one.items()}
    d = disagreement(data['posterior_context'])
    result.update(disagreement_zero=d <= 1e-15,
                  disagreement_low=(d > 1e-15) & (d <= .01),
                  disagreement_medium=(d > .01) & (d <= .05),
                  disagreement_high=d > .05)
    return result


def bootstrap(values, indices):
    values = np.asarray(values, np.float64)
    require(values.ndim == 1 and len(values) == 16 and np.isfinite(values).all(), 'Expected 16 paired block values')
    samples = values[indices].mean(1)
    return dict(mean=float(values.mean()), percentile95=np.quantile(samples, [.025, .975]).tolist(),
                favorable_negative_blocks=int((values < 0).sum()), blocks=16, block_values=values.tolist(),
                interpretation='Pointwise paired whole-block percentile interval; conditional on this generator, selected LR procedure and fixed protocol')


def _array_hash(data, exclude=()):
    digest = hashlib.sha256()
    for key in sorted(set(data) - set(exclude)):
        value = np.ascontiguousarray(data[key])
        digest.update(key.encode()); digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode()); digest.update(value.tobytes())
    return digest.hexdigest()


def analyze(output, evaluation_dirs, spec):
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    expected = {f'{b}__{a}__{arm}' for b in BLOCKS for a in ARCHITECTURES for arm in ARMS}
    reports = [(Path(path), read_json(Path(path)/'REPORT.json')) for path in evaluation_dirs]
    require(len(reports) == 128 and {r['fit'] for _, r in reports} == expected, 'Analysis requires all 128 unique final fits')
    curves, groups, block_data_hash, resources, ranking_representations = {}, {}, {}, {}, {}
    initialization, training_data, learning_rates = {}, {}, {}
    all_fields = ('brier', 'logloss', 'auc', 'ap')
    for path, report in reports:
        require(sha(path/'PREDICTIONS.npz') == report['prediction_sha256'], 'Prediction checksum mismatch')
        data = load_npz(path/'PREDICTIONS.npz')
        block = report['block']; method = report['architecture'] + '/' + report['arm']
        init_key = (block, report['architecture'])
        require(init_key not in initialization or initialization[init_key] == report['initialization_sha256'],
                'Within-architecture paired initialization differs')
        require(block not in training_data or training_data[block] == report['training_assets_sha256'],
                'Architectures or arms trained on different block assets')
        require(report['architecture'] not in learning_rates or learning_rates[report['architecture']] == report['learning_rate'],
                'Main fits did not share one selected learning rate per architecture')
        initialization[init_key] = report['initialization_sha256']
        training_data[block] = report['training_assets_sha256']
        learning_rates[report['architecture']] = report['learning_rate']
        signature = _array_hash(data, ('logits', 'probability'))
        require(block not in block_data_hash or block_data_hash[block] == signature, 'Models did not share identical test data/clock forecasts')
        masks = strata(data)
        forecasts = {method: data['probability']}
        if block not in block_data_hash:
            forecasts.update({'direct/' + name: data['direct_' + name] for name in DIRECT_METHODS})
        block_data_hash[block] = signature
        for name, probability in forecasts.items():
            curve = {str(h+1): metrics(data['labels'][:, h], probability[:, h]) for h in range(8)}
            summary = {field: finite_mean([curve[str(h)][field] for h in (5, 6, 7, 8)]) for field in all_fields}
            taught = {field: finite_mean([curve[str(h)][field] for h in (1, 2, 3, 4)]) for field in all_fields}
            curves.setdefault(block, {})[name] = dict(per_horizon=curve, primary=summary, taught=taught)
            group = {}
            for stratum, mask in masks.items():
                selected = {str(h+1): metrics(data['labels'][mask[:, h], h], probability[mask[:, h], h]) for h in range(8)}
                group[stratum] = dict(per_horizon=selected,
                    primary={field: finite_mean([selected[str(h)][field] for h in (5, 6, 7, 8)]) for field in all_fields},
                    primary_rows=sum(selected[str(h)]['rows'] for h in (5, 6, 7, 8)))
            groups.setdefault(block, {})[name] = group
        resources[report['fit']] = {key: report[key] for key in ('evaluation_seconds', 'candidate_horizon_scores', 'predictions_per_second')}
        ranking_representations[report['fit']] = report['ranking_representation_check']
    names = [a+'/'+arm for a in ARCHITECTURES for arm in ARMS] + ['direct/'+name for name in DIRECT_METHODS]
    means = {name: {field: finite_mean([curves[b][name]['primary'][field] for b in BLOCKS]) for field in all_fields} for name in names}
    taught = {name: {field: finite_mean([curves[b][name]['taught'][field] for b in BLOCKS]) for field in all_fields} for name in names}
    per_horizon = {name: {str(h): {field: finite_mean([curves[b][name]['per_horizon'][str(h)][field] for b in BLOCKS])
                                   for field in all_fields} for h in range(1, 9)} for name in names}
    indices = np.random.default_rng(int(spec['bootstrap_seed'])).integers(0, 16, size=(10000, 16))
    np.save(output/'BOOTSTRAP_INDICES.npy', indices, allow_pickle=False)
    contrasts = {}
    pairs = []
    for architecture in ARCHITECTURES:
        pairs.extend((architecture+'/fitted_soft', architecture+'/'+other) for other in ('equal', 'hard', 'raw'))
        pairs.append((architecture+'/fitted_soft', 'direct/context_soft'))
    for first, second in pairs:
        key = first + ' minus ' + second
        values = [curves[b][first]['primary']['brier'] - curves[b][second]['primary']['brier'] for b in BLOCKS]
        contrasts[key] = bootstrap(values, indices)
    interaction = [curves[b]['graphmixer/fitted_soft']['primary']['brier'] - curves[b]['graphmixer/equal']['primary']['brier']
                   - curves[b]['tgn/fitted_soft']['primary']['brier'] + curves[b]['tgn/equal']['primary']['brier'] for b in BLOCKS]
    contrasts['architecture interaction: GraphMixer soft-equal minus TGN soft-equal'] = bootstrap(interaction, indices)
    subgroup_summary = {}
    for group_name in next(iter(groups.values()))['tgn/raw']:
        subgroup_summary[group_name] = {}
        for name in names:
            subset = [groups[b][name][group_name] for b in BLOCKS]
            subgroup_summary[group_name][name] = dict(
                primary={field: finite_mean([r['primary'][field] for r in subset]) for field in all_fields},
                defined_blocks=sum(r['primary']['brier'] is not None for r in subset),
                primary_rows=sum(r['primary_rows'] for r in subset),
                counts_by_block={b: groups[b][name][group_name]['primary_rows'] for b in BLOCKS})
    result = dict(methods=means, taught_h1_h4=taught, per_horizon=per_horizon, contrasts=contrasts, subgroups=subgroup_summary,
                  blocks=curves, subgroup_blocks=groups, resources=resources,
                  neural_logit_probability_ranking_checks=ranking_representations,
                  primary_comparisons=['tgn/fitted_soft minus tgn/equal', 'graphmixer/fitted_soft minus graphmixer/equal'],
                  pairing_verified={'initialization_within_architecture': True, 'same_training_assets': True,
                                    'same_test_assets_and_direct_forecasts': True, 'selected_learning_rates': learning_rates},
                  scientific_pass_fail=None,
                  inference='16 fresh main calibration/training/test blocks; validation selection shared across main blocks. Pointwise intervals are not multiplicity-adjusted or population-wide proofs.',
                  evidence='Saved predictions only; this analysis is not independent neural replay.',
                  auc_convention='Within each horizon, exact ties receive half credit; average defined horizons then blocks.',
                  ap_convention='Average precision at distinct-score thresholds; no-positive cases undefined.',
                  logloss_clip=1e-7, bootstrap_indices_sha256=sha(output/'BOOTSTRAP_INDICES.npy'))
    write_json(output/'SUMMARY.json', result)
    lines = ['# Matched TGN–GraphMixer results', '', 'Lower Brier and log loss are better. Primary means equally weight motifs within horizon, h5–h8, and 16 blocks.', '',
             '| Method | Brier | Log loss | AUC | AP |', '|---|---:|---:|---:|---:|']
    def format_value(value):
        return 'undefined' if value is None else f'{value:.6g}'
    for name in names:
        lines.append('| '+name+' | '+' | '.join(format_value(means[name][field]) for field in all_fields)+' |')
    lines.extend(['', '## Taught h1–h4 means', '', '| Method | Brier | Log loss | AUC | AP |', '|---|---:|---:|---:|---:|'])
    for name in names:
        lines.append('| '+name+' | '+' | '.join(format_value(taught[name][field]) for field in all_fields)+' |')
    lines.extend(['', '## Paired primary-horizon Brier differences', '', 'Negative favors the first predictor. Intervals are pointwise paired-block bootstrap intervals, not an omnibus pass/fail rule.', '',
                  '| Contrast | Difference | 95% interval | Favorable blocks |', '|---|---:|---|---:|'])
    for name, value in contrasts.items():
        lower, upper = value['percentile95']
        lines.append(f"| {name} | {value['mean']:.6g} | [{lower:.6g}, {upper:.6g}] | {value['favorable_negative_blocks']}/16 |")
    lines.extend(['', '## Every horizon', '', '| Method | h1 | h2 | h3 | h4 | h5 | h6 | h7 | h8 |', '|---|'+'---:|'*8])
    for name in names:
        lines.append('| '+name+' | '+' | '.join(format_value(per_horizon[name][str(h)]['brier']) for h in range(1, 9))+' |')
    lines.extend(['', '## Every paired block', '', '| Block | TGN soft − equal | GraphMixer soft − equal | TGN soft − direct | GraphMixer soft − direct |', '|---|---:|---:|---:|---:|'])
    for block in BLOCKS:
        c = curves[block]
        values = [c[a+'/fitted_soft']['primary']['brier']-c[a+'/'+b if b=='equal' else 'direct/context_soft']['primary']['brier']
                  for a,b in [('tgn','equal'),('graphmixer','equal'),('tgn','direct'),('graphmixer','direct')]]
        lines.append('| '+block+' | '+' | '.join(format_value(v) for v in values)+' |')
    lines.extend(['', '## Conditional subgroups', '', 'Counts below are candidate–horizon placements (h5–h8), not independent model replications. Empty groups remain undefined; diagnostic true clocks and hidden sharing indicators are not deployable routing inputs.', '',
                  '| Subgroup | Placements | TGN soft | TGN equal | GraphMixer soft | GraphMixer equal | Direct context-soft |', '|---|---:|---:|---:|---:|---:|---:|'])
    for name, row in subgroup_summary.items():
        methods = ['tgn/fitted_soft','tgn/equal','graphmixer/fitted_soft','graphmixer/equal','direct/context_soft']
        lines.append('| '+name+' | '+str(row['tgn/fitted_soft']['primary_rows'])+' | '+' | '.join(format_value(row[m]['primary']['brier']) for m in methods)+' |')
    lines.extend(['', '## Interpretation boundaries', '', '- Phase arms repeat after four steps by construction; accuracy is not learned recurrence extrapolation.',
                  '- Matching the query-bank norm does not match fused activations or optimization trajectories.',
                  '- A gain over a neural control does not establish superiority to direct fitted probability forecasting.',
                  '- Architectures differ in memory, parameter count, and computation. Within-architecture effects are the primary portability test.',
                  '- Hyperparameters were chosen on two separate development blocks, not on these test labels.',
                  '- `SUMMARY.json` contains full-precision values, every subgroup/block/horizon and resource records.', ''])
    (output/'RESULTS.md').write_text('\n'.join(lines), encoding='utf-8')
    write_json(output/'REPORT.json', dict(phase='analyze', evaluated_fits=128, blocks=16,
               summary_sha256=sha(output/'SUMMARY.json'), results_sha256=sha(output/'RESULTS.md'),
               scientific_pass_fail=None, bootstrap_unit='whole paired calibration/training/test block',
               training_or_inference_executed_by_analysis=False))
