"""Saved-score analysis only; no estimator fitting or neural imports.

Every candidate row must agree before contrasts or fixed averages are computed.
Seed intervals are conditional descriptions, not independent graph inference.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import numpy as np
from wiki_retention import sha


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def choose(path, names):
    matches = [Path(path)/name for name in names if (Path(path)/name).is_file()]
    require(len(matches) == 1, 'Expected one prediction file under '+str(path)+': '+str(matches))
    return matches[0]


def alias(data, *names):
    for name in names:
        if name in data:
            return data[name]
    raise RuntimeError('Missing saved field: '+str(names))


def alignment(left, right):
    compact = 'shared_feature_sha256' in left
    if compact:
        require(str(np.asarray(left['shared_feature_sha256']).item()) == right.get('_source_sha256') and
                str(np.asarray(left['shared_feature_digest_kind']).item()) == 'file_sha256',
                'Compact scores refer to another shared metadata file')
    fields = [('query_indices', 'query_global_row'), ('offsets',)]
    if not compact:
        fields += [('dst', 'candidate_dst')]
    for names in fields:
        require(np.array_equal(alias(left, *names), alias(right, *names)),
                'Candidate alignment differs for '+names[0])
    if compact:
        require(len(left['logits']) == len(left['probabilities']) == int(right['offsets'][-1]),
                'Compact score coverage differs from authenticated candidate list')


def baseline_metadata(path):
    """Retain shared identities and positive-query subgroups, not 13 large scores."""
    with np.load(path, allow_pickle=False) as archive:
        names = ['query_indices', 'offsets', 'dst' if 'dst' in archive else 'candidate_dst']
        result = {name: archive[name] for name in names}
        positions = result['offsets'][:-1]
        for name in ('masses','available','entropy','pair_count'):
            values = archive[name]
            result[name] = values if len(values) == len(positions) else values[positions]
    result['_source_sha256'] = sha(path)
    return result


def reciprocal_ranks(scores, offsets):
    scores, offsets = np.asarray(scores), np.asarray(offsets)
    require(scores.ndim == 1 and np.isfinite(scores).all() and offsets.ndim == 1 and
            offsets[0] == 0 and offsets[-1] == len(scores) and np.all(np.diff(offsets) > 1),
            'Malformed complete ranking rows')
    result = []
    for left, right in zip(offsets[:-1], offsets[1:]):
        row = scores[int(left):int(right)]
        rank = np.float32(1 + .5*(np.count_nonzero(row[1:] > row[0])+
                                 np.count_nonzero(row[1:] >= row[0])))
        result.append(float(np.float32(1.)/rank))
    return np.asarray(result, np.float64)


def seed_summary(values):
    values = [float(x) for x in values]
    require(values and all(math.isfinite(x) for x in values), 'Invalid seed summary')
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else None
    interval = None
    if len(values) in (3,5):
        critical = {3: 4.302652729911275, 5: 2.7764451051977987}[len(values)]
        half = critical * sd/math.sqrt(len(values))
        interval = [mean-half, mean+half]
    return {'n_seeds': len(values), 'mean': mean, 'sample_sd': sd,
            'minimum': min(values), 'maximum': max(values),
            'descriptive_95_percent_t_interval': interval,
            'interval_scope': 'Training-seed variation conditional on one graph, split and implementation; not graph-population uncertainty'}


def sampling_summary(values, population):
    """SRS-without-replacement design uncertainty, conditional on fixed models.

    No assumption of independent temporal events is needed for the finite-
    population sampling variance. The normal interval is an approximation;
    it is not a joint training+query interval or a graph-population interval.
    """
    values = np.asarray(values, np.float64); n = len(values); population = int(population)
    require(values.ndim == 1 and 1 < n <= population and np.isfinite(values).all(), 'Invalid sample uncertainty input')
    mean = float(values.mean())
    se = math.sqrt((1-n/population)*float(values.var(ddof=1))/n)
    return {'mean': mean, 'sample_queries': n, 'population_queries': population,
        'finite_population_standard_error': se,
        'approximate_95_percent_sampling_interval': [mean-1.959963984540054*se, mean+1.959963984540054*se],
        'scope': 'SRS query-selection uncertainty conditional on the fitted models and finite chronological split; not combined with seed variability',
        'not_full_benchmark_score': True}


def subgroup_masks(baseline):
    positions = baseline['offsets'][:-1]
    n = len(positions)
    def positive(name):
        value = baseline[name]
        return value if len(value) == n else value[positions]
    available = positive('available').astype(bool)
    counts = positive('pair_count')
    entropy = positive('entropy')
    masses = positive('masses')
    return {'all': np.ones(n, bool), 'clock_unavailable': ~available,
            'zero_pair_records': counts == 0, 'one_pair_record': counts == 1,
            'multiple_pair_records': counts >= 2,
            'entropy_below_0_5': available & (entropy < .5),
            'entropy_at_least_0_5': available & (entropy >= .5),
            'hard_stationary': available & (np.argmax(masses, axis=1) == 0),
            'hard_daily': available & (np.argmax(masses, axis=1) == 1),
            'hard_weekly': available & (np.argmax(masses, axis=1) == 2)}


def analyze(data_dir, fit_dirs, test_dirs, baseline_dir, out, spec):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    seeds, hosts, arms = spec['training']['seeds'], spec['hosts'], spec['arms']
    keys = [f'{h}__{a}__{s}' for h in hosts for a in arms for s in seeds]
    from wiki_data import load_data
    from wiki_sampling import selected_queries, verify_sampling
    data = load_data(data_dir) if 'sampling' in spec else None
    sample_identity = verify_sampling(data_dir, data, spec) if data is not None else None
    require(set(fit_dirs) == set(test_dirs) == set(keys), 'Analysis requires every prespecified fit and test')
    base_paths = {
        'val': choose(baseline_dir['fit'], ['validation.npz', 'val_predictions.npz']),
        'test': choose(baseline_dir['test'], ['test.npz', 'test_predictions.npz'])}
    base = {split: baseline_metadata(path) for split, path in base_paths.items()}
    if data is not None:
        for split in ('val','test'):
            require(np.array_equal(base[split]['query_indices'], selected_queries(data,spec,split)),
                    'Saved baseline queries differ from frozen sampling plan')
    # Baseline scores also anchor candidate identities and history-only subgroups.
    baseline_rows, masks, baseline_rr = [], {}, {}
    for split, saved in base.items():
        masks[split] = subgroup_masks(saved)
        with np.load(base_paths[split], allow_pickle=False) as archive:
            for name in spec['baselines']['names']:
                scores = archive['scores_'+name]
                rr = reciprocal_ranks(scores, saved['offsets'])
                require(np.array_equal(rr, archive['mrr_'+name]), 'Saved baseline ranks disagree: '+name)
                baseline_rr[(split,name)] = rr
                baseline_rows.append({'split': split, 'baseline': name, 'mrr': float(rr.mean()),
                                      'queries': len(rr), 'seed_replication': 'deterministic single fixed baseline'})
                del scores
    rows, per_query, saved_paths = [], {}, {}
    for key in keys:
        host, arm, seed = key.split('__')
        fit_report = json.loads((Path(fit_dirs[key])/'REPORT.json').read_text())
        for split in ('val', 'test'):
            directory = fit_dirs[key] if split == 'val' else test_dirs[key]
            names = ['val_predictions.npz', 'validation.npz'] if split == 'val' else ['test_predictions.npz', 'test.npz']
            saved_path = choose(directory, names)
            saved = load(saved_path)
            alignment(saved, base[split])
            for field in ('masses', 'entropy', 'available', 'pair_count'):
                if field in saved:
                    a,b=saved[field],base[split][field]
                    if len(a) != len(b):
                        a = a[saved['offsets'][:-1]]
                    require(a.shape==b.shape and np.allclose(a,b,atol=1e-12,rtol=0),
                            'Neural and direct history features differ: '+key+'/'+field)
            logits = alias(saved, 'logits')
            probability = alias(saved, 'probabilities', 'probability')
            require(np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1)),
                    'Malformed neural probabilities')
            rr = reciprocal_ranks(logits, saved['offsets'])
            prr = reciprocal_ranks(probability, saved['offsets'])
            for field in ('mrr_per_query', 'logit_mrr_per_query'):
                if field in saved:
                    require(np.array_equal(rr, saved[field]), 'Saved neural logit ranks disagree: '+key)
            if 'sigmoid_mrr_per_query' in saved:
                require(np.array_equal(prr,saved['sigmoid_mrr_per_query']), 'Saved neural sigmoid ranks disagree: '+key)
            rows.append({'split': split, 'host': host, 'arm': arm, 'seed': int(seed),
                         'mrr': float(rr.mean()), 'sigmoid_mrr': float(prr.mean()),
                         'queries': len(rr), 'selected_epoch': fit_report.get('selected_epoch', fit_report.get('best_epoch'))})
            per_query[(split, host, arm, int(seed))] = rr
            if arm in ('hard', 'soft'):
                saved_paths[(split, host, arm, int(seed))] = saved_path
            del saved, logits, probability
    for split in ('val', 'test'):
        for host in hosts:
            for seed in seeds:
                # Hold only this pair of probability vectors, never all seeds.
                with np.load(saved_paths[(split, host, 'hard', seed)], allow_pickle=False) as archive:
                    hard = archive['probabilities']
                with np.load(saved_paths[(split, host, 'soft', seed)], allow_pickle=False) as archive:
                    soft = archive['probabilities']
                avg = .5*(hard+soft)
                rr = reciprocal_ranks(avg, base[split]['offsets'])
                rows.append({'split': split, 'host': host, 'arm': 'fixed_average', 'seed': seed,
                             'mrr': float(rr.mean()), 'sigmoid_mrr': float(rr.mean()), 'queries': len(rr),
                             'selected_epoch': 'two independently validation-selected constituent epochs'})
                per_query[(split, host, 'fixed_average', seed)] = rr
                del hard, soft, avg
    aggregates, contrasts, subgroup_rows = [], [], []
    comparisons = [('soft', 'hard'), ('soft', 'equal'), ('soft', 'raw'), ('soft', 'native'),
                   ('equal', 'hard'), ('fixed_average', 'soft')]
    for split in ('val', 'test'):
        for host in hosts:
            for arm in arms+['fixed_average']:
                values = [per_query[(split, host, arm, s)].mean() for s in seeds]
                aggregates.append({'split': split, 'host': host, 'arm': arm, **seed_summary(values)})
                for name, mask in masks[split].items():
                    vals = [per_query[(split, host, arm, s)][mask].mean() for s in seeds] if mask.any() else []
                    subgroup_rows.append({'split': split, 'host': host, 'arm': arm, 'subgroup': name,
                                          'positive_queries': int(mask.sum()),
                                          'mean_mrr': float(np.mean(vals)) if vals else None,
                                          'seed_values': [float(v) for v in vals]})
            for left, right in comparisons:
                differences = [(per_query[(split, host, left, s)]-per_query[(split, host, right, s)]).mean() for s in seeds]
                contrasts.append({'split': split, 'host': host, 'contrast': left+' minus '+right,
                                  'seed_differences': [float(v) for v in differences],
                                  'primary': (left, right) in [('soft', 'hard'), ('soft', 'equal')],
                                  **seed_summary(differences)})
                for name, mask in masks[split].items():
                    vals = [(per_query[(split, host, left, s)]-per_query[(split, host, right, s)])[mask].mean()
                            for s in seeds] if mask.any() else []
                    subgroup_rows.append({'split': split, 'host': host, 'arm': left+' minus '+right,
                                          'subgroup': name, 'positive_queries': int(mask.sum()),
                                          'mean_mrr': float(np.mean(vals)) if vals else None,
                                          'seed_values': [float(v) for v in vals]})
    query_sampling, baseline_contrasts = [], []
    for split in ('val','test'):
        population = (int(data['metadata']['split_bounds'][split][1]-data['metadata']['split_bounds'][split][0])
                      if data is not None else len(base[split]['query_indices']))
        for host in hosts:
            for left,right in comparisons:
                differences = np.mean([per_query[(split,host,left,s)]-per_query[(split,host,right,s)] for s in seeds], axis=0)
                query_sampling.append({'split':split, 'host':host, 'contrast':left+' minus '+right,
                    'validation_selection_caveat': split == 'val',
                    **sampling_summary(differences,population)})
            for name in spec['baselines']['names']:
                differences = [per_query[(split,host,'soft',s)]-baseline_rr[(split,name)] for s in seeds]
                baseline_contrasts.append({'split':split,'host':host,'contrast':'soft minus '+name,
                    'seed_differences':[float(x.mean()) for x in differences],
                    'seed_summary':seed_summary([x.mean() for x in differences]),
                    'query_sampling':sampling_summary(np.mean(differences,axis=0),population),
                    'validation_selection_caveat':split=='val', 'primary':False})
    report = {'status': 'complete_saved_score_analysis', 'scientific_pass_fail': None,
              'scope': 'Full chronological tgbl-wiki-v2 history; presampled validation/test queries with all official candidates; development comparison, not full leaderboard evaluation',
              'score_convention': 'Primary raw-logit official tie-averaged MRR; sigmoid MRR also reported',
              'new_model_execution': False, 'rows': rows, 'aggregates': aggregates,
              'paired_contrasts': contrasts, 'baselines': baseline_rows, 'subgroups': subgroup_rows,
              'query_sampling_contrasts':query_sampling, 'strong_baseline_contrasts':baseline_contrasts,
              'sampling_interval_caveat':'Test intervals condition on already selected fits. Validation intervals describe the fixed selected models but do not correct checkpoint-selection optimism.',
              'sample_identity_sha256':sample_identity,
              'prediction_alignment_verified': True, 'saved_rank_arithmetic_verified': True,
              'shared_metadata_sha256': {s:b['_source_sha256'] for s,b in base.items()},
              'analysis_memory_policy': 'One neural score file or hard/soft pair at a time; baseline scores streamed by column'}
    (out/'REPORT.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    for name, records in [('RUNS', rows), ('BASELINES', baseline_rows), ('CONTRASTS', contrasts), ('SUBGROUPS', subgroup_rows)]:
        with (out/(name+'.csv')).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader(); writer.writerows(records)
    lines = ['# Bounded Wikipedia comparison results', '',
             'Primary scores are mean logit MRR on fixed sampled queries, retaining every official candidate for each selected query. All events update history. This is not a full TGB leaderboard evaluation.', '',
             f'Intervals summarize {len(seeds)} paired training seeds on one graph, not independent graph replication. Separate finite-population query-sampling intervals are saved in REPORT.json; they are not a joint seed-and-query interval.', '',
             '| Host | Arm | Validation MRR | Test MRR | Test seed SD |', '|---|---|---:|---:|---:|']
    lookup = {(r['split'],r['host'],r['arm']):r for r in aggregates}
    for host in hosts:
        for arm in arms+['fixed_average']:
            a,b=lookup[('val',host,arm)],lookup[('test',host,arm)]
            lines.append(f"| {host} | {arm} | {a['mean']:.4f} | {b['mean']:.4f} | {b['sample_sd']:.4f} |")
    lines += ['', '## Prespecified paired comparisons', '', '| Host | Test contrast | Mean difference | Descriptive 95% seed interval |', '|---|---|---:|---|']
    for row in contrasts:
        if row['split']=='test':
            interval=row['descriptive_95_percent_t_interval']
            label=f'[{interval[0]:+.4f}, {interval[1]:+.4f}]' if interval is not None else 'Not available'
            lines.append(f"| {row['host']} | {row['contrast']} | {row['mean']:+.4f} | {label} |")
    lines += ['', '## Strong simple baselines', '', '| Baseline | Validation MRR | Test MRR |', '|---|---:|---:|']
    for name in spec['baselines']['names']:
        v=next(r for r in baseline_rows if r['split']=='val' and r['baseline']==name)
        t=next(r for r in baseline_rows if r['split']=='test' and r['baseline']==name)
        lines.append(f"| {name} | {v['mrr']:.4f} | {t['mrr']:.4f} |")
    lines += ['', 'Per-seed results, subgroup sizes and all unrounded values are retained in REPORT.json and the companion CSVs. No equivalence conclusion or binary scientific gate is inferred from these descriptive comparisons.', '']
    (out/'RESULTS.md').write_text('\n'.join(lines))
    return report


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--inputs',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--spec',type=Path,required=True)
    args=parser.parse_args()
    value=json.loads(args.inputs.read_text())
    analyze(value['data'],value['fits'],value['tests'],value['baselines'],args.output,json.loads(args.spec.read_text()))


if __name__=='__main__':
    main()
