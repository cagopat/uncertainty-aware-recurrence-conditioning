"""Explicit user-run training and held-out evaluation. No work on import."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time
import numpy as np
from wiki_retention import (shared_source, initialize_retention, retire_superseded,
                            rank_arrays, save_arrays, resume_best_scores,
                            write_json as atomic_write_json, POLICY,
                            retire_epoch_checkpoints, verify_retired_checkpoint)
from wiki_sampling import selected_queries, verify_sampling, array_sha


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def write_json(path, value):
    atomic_write_json(path, value)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def data_identity(data_dir):
    root = Path(data_dir)
    return {p.name: sha(p) for p in sorted(root.iterdir()) if p.is_file() and p.suffix in ('.json', '.npz')}


def clock_at(data, spec, end):
    from wiki_clock import StreamingClock
    clock = StreamingClock(spec, int(data['t'][0]))
    if end:
        clock.observe(data['src'][:end], data['dst'][:end], data['t'][:end])
    return clock


def deadline(started, spec):
    require(time.monotonic()-started < float(spec['training'].get('unit_timeout_seconds', 86400)),
            'Unit timeout reached; preserve partial attempt and inspect before retry')


def official_evaluator():
    from wiki_models import imports
    imports()
    # The minimal vendored tgb package is installed on sys.path by data loading.
    from tgb.linkproppred.evaluate import Evaluator
    return Evaluator(name='tgbl-wiki')


def score_chunks(model, src, dst, qt, features, cutoff, chunk_size):
    import torch
    values = []
    for begin in range(0, len(src), int(chunk_size)):
        end = min(begin+int(chunk_size), len(src))
        values.append(model.score(src[begin:end], dst[begin:end], qt[begin:end],
            features['masses'][begin:end], features['available'][begin:end], cutoff))
    return torch.cat(values)


def train_epoch(model, data, spec, seed, epoch, optimizer, stop=None, start=0, reset=True, clock=None):
    """One online epoch, resetting history but retaining parameters/optimizer."""
    import torch
    from wiki_data import iter_batches, training_negatives
    model.train()
    if reset:
        require(start == 0, 'Cold epoch must begin at first training event')
        model.reset_history()
    else:
        require(model.cursor == start, 'Warm training segment cursor differs')
    end_train = int(data['metadata']['train_end']) if stop is None else int(stop)
    clock = clock_at(data, spec, start) if clock is None else clock
    negative = training_negatives(data, seed, epoch=epoch)
    losses = []; started = time.monotonic(); updates = 0
    for begin, end in iter_batches(data, start, end_train, int(spec['training']['batch_size'])):
        cutoff = int(data['t'][begin])
        src = np.concatenate((data['src'][begin:end], data['src'][begin:end]))
        dst = np.concatenate((data['dst'][begin:end], negative[begin:end]))
        qt = np.concatenate((data['t'][begin:end], data['t'][begin:end]))
        features = clock.features(src, dst, qt, cutoff)
        optimizer.zero_grad(set_to_none=True)
        logits = score_chunks(model, src, dst, qt, features, cutoff, spec['model']['query_chunk_size'])
        n = end-begin
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logits[:n], torch.ones_like(logits[:n]))+
                torch.nn.functional.binary_cross_entropy_with_logits(logits[n:], torch.zeros_like(logits[n:])))
        require(bool(torch.isfinite(loss)), 'Nonfinite training loss')
        # Native online ordering: score first, stage observed messages, backprop,
        # optimize, detach. Current edge text is visible only in this ingest.
        model.ingest(begin, end)
        loss.backward(); optimizer.step(); model.detach()
        clock.observe(data['src'][begin:end], data['dst'][begin:end], data['t'][begin:end])
        losses.append((float(loss.detach().cpu()), n)); updates += 1
        if updates % 50 == 0 or end == end_train:
            print(json.dumps({'event': 'training_progress', 'host': model.host, 'arm': model.arm,
                'seed': seed, 'epoch': epoch, 'events': end, 'total_events': end_train,
                'updates': updates, 'elapsed_seconds': time.monotonic()-started}), flush=True)
        deadline(started, spec)
    return {'loss': sum(v*n for v,n in losses)/sum(n for _,n in losses),
            'updates': updates, 'events': end_train-start, 'elapsed_seconds': time.monotonic()-started}


def evaluate(model, data, spec, split, clock=None, max_queries=None, keep=True,
             feature_source=None, profile=False, start_query=0,
             selected_query_indices=None, stop_query=None):
    """Score locked query rows, but ingest every event in canonical batches.

    Explicit window arguments are for engineering fixtures only. Scientific
    calls traverse the complete split with the same frozen sample every epoch.
    """
    import torch
    from wiki_data import iter_batches
    split_start, split_stop = map(int, data['metadata']['split_bounds'][split])
    require(isinstance(start_query, (int, np.integer)) and start_query >= 0, 'Invalid evaluation window')
    start = split_start+int(start_query)
    canonical = list(iter_batches(data, split_start, split_stop, int(spec['training']['batch_size'])))
    boundaries = {begin for begin, _ in canonical}
    require(start in boundaries, 'Engineering window must start at an original timestamp-safe batch boundary')
    stop = split_stop if stop_query is None else split_start+int(stop_query)
    require(start < stop <= split_stop and stop in {end for _, end in canonical}, 'Invalid canonical window stop')
    require(model.cursor == start, 'Evaluation did not start from the exact preceding stream state')
    negative = data['negatives'][split]
    queries = negative['query_indices']
    require(np.array_equal(queries, np.arange(split_start, split_stop)), 'Official query coverage/order differs')
    if selected_query_indices is not None:
        selection = np.asarray(selected_query_indices)
        require(selection.ndim == 1 and selection.dtype.kind in 'iu' and len(selection) > 0 and
                np.all(np.diff(selection) > 0) and selection[0] >= start and selection[-1] < stop,
                'Invalid explicit engineering query rows')
        require(max_queries is None, 'Do not combine explicit sample with legacy max_queries')
    elif max_queries is not None:
        require(int(max_queries) > 0, 'Invalid engineering query cap')
        selection = np.arange(start, min(stop, start+int(max_queries)), dtype=np.int64)
    else:
        require(start_query == 0 and stop_query is None, 'Window evaluation requires explicit query rows')
        selection = selected_queries(data, spec, split)
    shared = shared_source(feature_source)
    if clock is None:
        clock = clock_at(data, spec, start)
    evaluator = official_evaluator()
    model.eval()  # Official TGN transition flushes pending training messages.
    logs = []; probs = []; all_dst = []; all_mass = []; all_avail = []; all_entropy = []; all_count = []
    rr_logit = []; rr_prob = []; offsets = [0]; query_rows = []; cutoffs = []
    started = time.monotonic(); ingested_events = 0
    timings = {name: 0. for name in ('features','forward_and_transfer','ranking','state_update','assembly')}
    def tick():
        if profile and torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.monotonic()
    with torch.no_grad():
        for begin, end in iter_batches(data, start, stop, int(spec['training']['batch_size'])):
            section_started = tick()
            cutoff = int(data['t'][begin])
            candidates = []; qsrc = []; qtime = []; sizes = []
            left, right = np.searchsorted(selection, [begin, end])
            batch_rows = selection[left:right]
            for row in batch_rows:
                qi = row-split_start; a, b = map(int, negative['offsets'][qi:qi+2])
                dst = np.concatenate(([data['dst'][row]], negative['dst'][a:b])).astype(np.int64)
                candidates.append(dst); qsrc.append(np.full(len(dst), data['src'][row], np.int64))
                qtime.append(np.full(len(dst), data['t'][row], np.int64)); sizes.append(len(dst))
            if candidates:
                src = np.concatenate(qsrc); dst = np.concatenate(candidates); qt = np.concatenate(qtime)
                features = (clock.features(src, dst, qt, cutoff) if shared is None else
                            shared.rows(batch_rows, src, dst, qt, sizes, cutoff, data))
                now = tick(); timings['features'] += now-section_started; section_started = now
                logits = score_chunks(model, src, dst, qt, features, cutoff, spec['model']['query_chunk_size'])
                ln = logits.detach().cpu().numpy(); pn = logits.sigmoid().cpu().numpy()
                require(np.isfinite(ln).all() and np.isfinite(pn).all(), 'Nonfinite held-out prediction')
                now = tick(); timings['forward_and_transfer'] += now-section_started; section_started = now
                local = 0
                for row, size in zip(batch_rows, sizes):
                    for values, holder in ((ln, rr_logit), (pn, rr_prob)):
                        values = values[local:local+size]
                        holder.append(float(evaluator.eval({'y_pred_pos': values[:1],
                            'y_pred_neg': values[1:], 'eval_metric': ['mrr']})['mrr']))
                    offsets.append(offsets[-1]+size); query_rows.append(row); cutoffs.append(cutoff)
                    local += size
                now = tick(); timings['ranking'] += now-section_started; section_started = now
                if keep:
                    logs.append(ln); probs.append(pn)
                    if shared is None:
                        all_dst.append(dst); all_mass.append(features['masses']); all_avail.append(features['available'])
                        all_entropy.append(features['entropy']); all_count.append(features['pair_count'])
                now = tick(); timings['assembly'] += now-section_started; section_started = now
            # Even when chunked for memory, the whole batch is invisible until
            # EVERY selected query has been scored. Never update per candidate.
            model.ingest(begin, end); model.detach()
            clock.observe(data['src'][begin:end], data['dst'][begin:end], data['t'][begin:end])
            ingested_events += end-begin
            timings['state_update'] += tick()-section_started
            if len(query_rows) % 2000 < end-begin or end == stop:
                print(json.dumps({'event': 'evaluation_progress', 'host': model.host, 'arm': model.arm,
                    'split': split, 'queries': len(query_rows), 'total_queries': len(selection),
                    'ingested_events': ingested_events, 'total_history_events': stop-start,
                    'elapsed_seconds': time.monotonic()-started}), flush=True)
            deadline(started, spec)
            if max_queries is not None and len(query_rows) >= max_queries:
                break
    require(np.array_equal(np.asarray(query_rows, np.int64), selection), 'Incomplete selected query coverage/order')
    if max_queries is None:
        require(ingested_events == stop-start and model.cursor == stop, 'Unscored history events were not fully ingested')
    report = {'logit_mrr': float(np.mean(rr_logit)), 'sigmoid_mrr': float(np.mean(rr_prob)),
              'queries': len(query_rows), 'candidate_rows': offsets[-1],
              'elapsed_seconds': time.monotonic()-started, 'split': split,
              'start_query': int(start_query), 'shared_feature_sha256': shared.digest if shared else None,
              'ingested_events': ingested_events, 'population_queries': split_stop-split_start,
              'selected_query_sha256': array_sha(selection),
              'history_events_thinned': False, 'official_negatives_thinned': False,
              'full_benchmark_result': False if 'sampling' in spec else None}
    prediction = None
    if keep:
        q = np.asarray(query_rows, np.int64)
        section_started = tick()
        prediction = {'query_indices': q, 'cutoff_t': np.asarray(cutoffs, np.int64),
            'offsets': np.asarray(offsets, np.int64),
            'logits': np.concatenate(logs), 'probabilities': np.concatenate(probs),
            'mrr_per_query': np.asarray(rr_logit), 'sigmoid_mrr_per_query': np.asarray(rr_prob)}
        if shared is None:
            prediction.update(query_src=data['src'][q], query_dst=data['dst'][q], query_t=data['t'][q],
                candidate_dst=np.concatenate(all_dst), masses=np.concatenate(all_mass),
                available=np.concatenate(all_avail), entropy=np.concatenate(all_entropy), pair_count=np.concatenate(all_count))
        else:
            prediction.update(shared_feature_sha256=np.asarray(shared.digest),
                              shared_feature_digest_kind=np.asarray(shared.digest_kind),
                              prediction_layout=np.asarray('score_only_v1_0_1'))
        timings['assembly'] += tick()-section_started
    report['elapsed_seconds'] = time.monotonic()-started
    report['profile_seconds'] = timings
    report['profiling_synchronized'] = bool(profile)
    return report, prediction, clock


def save_snapshot(path, model, optimizer, epoch, host, arm, seed, spec_hash, input_hashes, runtime):
    import torch
    from wiki_models import cpu_tree
    snapshot = {'state': model.snapshot(), 'optimizer': cpu_tree(optimizer.state_dict()),
        'epoch': epoch, 'host': host, 'arm': arm, 'seed': int(seed), 'spec_sha256': spec_hash,
        'data_sha256': input_hashes, 'runtime':runtime, 'torch_rng': torch.get_rng_state(),
        'cuda_rng': cpu_tree(torch.cuda.get_rng_state_all()) if torch.cuda.is_available() else [],
        'checkpoint_boundary': 'training_end_before_validation'}
    # Exclusive path: no earlier attempt or checkpoint is overwritten.
    with Path(path).open('xb') as handle:
        torch.save(snapshot, handle)
    write_json(str(path)+'.sha256.json', {'sha256': sha(path), 'bytes': Path(path).stat().st_size})


def load_snapshot(path):
    import torch
    path = Path(path)
    receipt = json.loads(Path(str(path)+'.sha256.json').read_text())
    require(sha(path) == receipt['sha256'], 'Checkpoint receipt mismatch')
    # Only our own hash-sealed local package-generated checkpoint is accepted.
    return torch.load(path, map_location='cpu', weights_only=False)


def restore_training_snapshot(model, optimizer, snapshot):
    """Shared by the scientific epoch-resume path and user-run resume fixture."""
    import torch
    model.restore(snapshot['state'])
    # Adam controls moment/step placement. Do not blindly move all slots to GPU.
    optimizer.load_state_dict(snapshot['optimizer'])
    torch.set_rng_state(snapshot['torch_rng'].cpu())
    if snapshot['cuda_rng']:
        torch.cuda.set_rng_state_all(snapshot['cuda_rng'])


def run_fit(data_dir, out, host, arm, seed, spec, resume_dir=None, feature_source=None):
    import torch
    from wiki_data import load_data
    from wiki_models import make_model
    from wiki_preflight import environment
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    data = load_data(data_dir); runtime = environment(spec)
    sample_identity = verify_sampling(data_dir, data, spec)
    require(feature_source is not None, 'Scientific fitting requires sealed shared validation features')
    shared = shared_source(feature_source)
    require(shared.digest_kind == 'file_sha256', 'Scientific shared features require an authenticated file')
    initialize_retention(out)
    identity = data_identity(data_dir)
    spec_hash = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    model = make_model(data, host, arm, seed, spec)
    params = model.parameter_report()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(spec['training']['lr']), weight_decay=0.)
    rows = []; first_epoch = 1; best = -float('inf'); best_epoch = None; stale = 0
    selected_source = None; selected_val = None
    if resume_dir is not None:
        # Read prior attempts only. Import complete epochs into this NEW attempt.
        # Retired scores/old checkpoints are not needed for continuation:
        # latest two + best checkpoints, metrics and all ranks are retained.
        previous = Path(resume_dir)
        require(previous.resolve() != out.resolve() and previous.is_dir() and not previous.is_symlink(),
                'Resume must preserve a regular earlier attempt')
        completed = sorted(previous.glob('epoch_*_METRICS.json'))
        if completed:
            require(json.loads((previous/'RETENTION_POLICY.json').read_text())['policy'] == POLICY,
                    'Cannot reinterpret an earlier retention protocol')
        for metric_file in completed:
            row = json.loads(metric_file.read_text()); epoch = int(row['epoch'])
            require(epoch == len(rows)+1, 'Resume epochs are not contiguous from one')
            require(row['retention_policy'] == POLICY and row['retained_candidate_predictions'] in
                    (None, f'epoch_{epoch:02d}_val.npz'), 'Invalid resume score-file identity')
            checkpoint = previous/f'epoch_{epoch:02d}.pt'
            require(row['runtime'] == runtime and row['spec_sha256'] == spec_hash and
                    row['data_sha256'] == identity and row['sample_identity_sha256'] == sample_identity,
                    'Resume numerical/data/sample/protocol identity differs')
            if checkpoint.exists():
                snap = load_snapshot(checkpoint)
                require(sha(checkpoint) == row['checkpoint_sha256'], 'Resume epoch checkpoint changed')
                require((snap['host'],snap['arm'],snap['seed'],snap['spec_sha256'],snap['data_sha256']) ==
                        (host,arm,int(seed),spec_hash,identity), 'Resume identity differs')
                require(snap['runtime'] == runtime, 'Resume snapshot runtime differs')
            else:
                verify_retired_checkpoint(previous, row)
            require(row['shared_feature_sha256'] == shared.digest, 'Resume shared inputs changed')
            ranks = previous/f'epoch_{epoch:02d}_RANKS.npz'
            require(sha(ranks) == row['query_ranks_sha256'], 'Resume validation ranks changed')
            with np.load(ranks, allow_pickle=False) as saved_ranks:
                require(float(saved_ranks['mrr_per_query'].mean()) == row['validation']['logit_mrr'] and
                        float(saved_ranks['sigmoid_mrr_per_query'].mean()) == row['validation']['sigmoid_mrr'],
                        'Resume metrics disagree with saved query ranks')
            for source in (checkpoint, Path(str(checkpoint)+'.sha256.json'), ranks, metric_file):
                if source == checkpoint and not source.exists():
                    continue
                target = out/source.name
                with source.open('rb') as a, target.open('xb') as b:
                    shutil.copyfileobj(a, b)
            rows.append(row)
            if row['validation']['logit_mrr'] > best:
                best = row['validation']['logit_mrr']; best_epoch = epoch; stale = 0
            else:
                stale += 1
        if rows:
            for source in previous.glob('RETIRE_epoch_*_checkpoint_after_*.json'):
                with source.open('rb') as a, (out/source.name).open('xb') as b:
                    shutil.copyfileobj(a,b)
            selected_record = rows[best_epoch-1]
            best_source = resume_best_scores(previous, selected_record)
            selected_val = out/f'epoch_{best_epoch:02d}_val.npz'
            with best_source.open('rb') as a, selected_val.open('xb') as b:
                shutil.copyfileobj(a, b)
            # Preserve a provenance link without mutating any earlier attempt.
            write_json(out/'IMPORTED_EPOCHS.json', {'source_attempt': str(previous.resolve()),
                'source_metrics': {p.name: sha(p) for p in completed},
                'best_candidate_source': str(best_source), 'best_candidate_sha256': sha(selected_val),
                'epochs_imported': len(rows), 'source_attempt_modified': False,
                'uncommitted_source_files_preserved': [p.name for p in sorted(previous.iterdir()) if p.is_file() and
                    (p.name.startswith('.') or
                     (p.name.startswith('epoch_') and len(p.name.split('_')) > 1 and
                      p.name.split('_')[1].split('.')[0].isdigit() and
                      int(p.name.split('_')[1].split('.')[0]) > len(rows)))]})
            last = load_snapshot(out/f'epoch_{rows[-1]["epoch"]:02d}.pt')
            restore_training_snapshot(model, optimizer, last)
            first_epoch = int(rows[-1]['epoch'])+1
            retire_epoch_checkpoints(out, rows, best_epoch)
    for epoch in range(first_epoch, int(spec['training']['epochs'])+1):
        if stale >= int(spec['training']['patience']):
            break
        train = train_epoch(model, data, spec, seed, epoch, optimizer)
        checkpoint = out/f'epoch_{epoch:02d}.pt'
        save_snapshot(checkpoint, model, optimizer, epoch, host, arm, seed, spec_hash, identity, runtime)
        val, predictions, _ = evaluate(model, data, spec, 'val', feature_source=shared)
        ranks = out/f'epoch_{epoch:02d}_RANKS.npz'
        save_arrays(ranks, rank_arrays(predictions))
        improved = val['logit_mrr'] > best
        pred = out/f'epoch_{epoch:02d}_val.npz' if improved else None
        if pred is not None:
            save_arrays(pred, predictions)
        row = {'epoch': epoch, 'runtime':runtime, 'training': train, 'validation': val,
               'checkpoint_sha256': sha(checkpoint), 'validation_predictions_sha256': sha(pred) if pred else None,
               'retained_candidate_predictions': pred.name if pred else None,
               'query_ranks_sha256': sha(ranks), 'shared_feature_sha256': shared.digest,
               'spec_sha256': spec_hash, 'data_sha256': identity,
               'sample_identity_sha256': sample_identity,
               'retention_policy': POLICY, 'candidate_scores_saved_only_if_new_best': True}
        metric_path = out/f'epoch_{epoch:02d}_METRICS.json'
        write_json(metric_path, row); rows.append(row)
        if improved:
            old_best = selected_val
            best = val['logit_mrr']; best_epoch = epoch; stale = 0
            selected_val = pred
            if old_best is not None:
                retire_superseded(out, old_best, pred, metric_path)
        else:
            stale += 1
        retire_epoch_checkpoints(out, rows, best_epoch)
        del predictions
    require(best_epoch is not None, 'No validation-selected checkpoint')
    selected_source = out/f'epoch_{best_epoch:02d}.pt'
    for source, name in ((selected_source, 'selected.pt'), (Path(str(selected_source)+'.sha256.json'), 'selected.pt.sha256.json')):
        with source.open('rb') as a, (out/name).open('xb') as b:
            shutil.copyfileobj(a, b)
    require(selected_val.is_file() and not (out/'val_predictions.npz').exists(), 'Selected score destination must be new')
    write_json(out/'FINAL_SCORE_MOVE.json', {'from': selected_val.name, 'to': 'val_predictions.npz',
        'sha256': sha(selected_val), 'reason': 'One canonical selected-score file; no duplicate candidate arrays'})
    selected_val.rename(out/'val_predictions.npz')
    report = {'host': host, 'arm': arm, 'seed': int(seed), 'runtime': runtime,
        'parameters': params, 'epochs': rows, 'selected_epoch': best_epoch,
        'validation': rows[best_epoch-1]['validation'], 'selection_metric': 'sampled_query_logit_mrr_with_official_per_query_rule',
        'selected_sha256': sha(out/'selected.pt'), 'validation_predictions_sha256': sha(out/'val_predictions.npz'),
        'test_evaluated': False, 'state_convention': 'online training-end state before official eval transition',
        'spec_sha256': spec_hash, 'data_sha256': identity,
        'shared_feature_sha256': shared.digest, 'retention_policy': POLICY,
        'sample_identity_sha256': sample_identity,
        'all_epoch_checkpoints_retained': False, 'all_epoch_query_ranks_retained': True,
        'checkpoint_scope': 'Latest two committed epoch checkpoints plus global best and canonical selected copy; retirement receipts retained',
        'candidate_score_scope': 'Selected validation only; superseded scores recorded in retirement ledgers'}
    write_json(out/'REPORT.json', report)
    return report


def evaluate_selected(data_dir, fitdir, out, spec, validation_feature_source=None, test_feature_source=None):
    import torch
    from wiki_data import load_data
    from wiki_models import make_model
    from wiki_preflight import environment
    fitdir, out = Path(fitdir), Path(out); out.mkdir(parents=True, exist_ok=True)
    report = json.loads((fitdir/'REPORT.json').read_text())
    runtime = environment(spec)
    require(runtime == report['runtime'], 'Selected-model evaluation runtime changed')
    data = load_data(data_dir)
    sample_identity = verify_sampling(data_dir, data, spec)
    require(sample_identity == report['sample_identity_sha256'], 'Selected-model query sample changed')
    require(validation_feature_source is not None and test_feature_source is not None,
            'Selected evaluation requires sealed validation and test shared inputs')
    validation_shared = shared_source(validation_feature_source)
    require(validation_shared.digest == report['shared_feature_sha256'], 'Shared validation source changed')
    require(data_identity(data_dir) == report['data_sha256'], 'Selected-model input changed')
    snapshot = load_snapshot(fitdir/'selected.pt')
    require(sha(fitdir/'selected.pt') == report['selected_sha256'], 'Selected checkpoint differs from fit report')
    require(sha(fitdir/'val_predictions.npz') == report['validation_predictions_sha256'],
            'Selected validation predictions differ from fit report')
    spec_hash = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    require(snapshot['spec_sha256'] == spec_hash == report['spec_sha256'], 'Evaluation protocol changed')
    model = make_model(data, report['host'], report['arm'], report['seed'], spec)
    model.restore(snapshot['state'])
    # Recreate the EXACT selected validation state; do not replay train with
    # final weights, which would replace the selected online state convention.
    val, rows, clock = evaluate(model, data, spec, 'val', feature_source=validation_shared)
    with np.load(fitdir/'val_predictions.npz', allow_pickle=False) as saved:
        require(np.array_equal(rows['query_indices'], saved['query_indices']) and
                np.array_equal(rows['offsets'], saved['offsets']) and
                str(saved['shared_feature_sha256'].item()) == validation_shared.digest,
                'Selected validation alignment changed')
        difference = float(np.max(np.abs(rows['logits']-saved['logits'])))
        require(np.allclose(rows['logits'], saved['logits'], atol=2e-6, rtol=2e-5),
                'Selected validation neural replay differs; test remains unopened')
        require(np.array_equal(rows['mrr_per_query'], saved['mrr_per_query']) and
                np.array_equal(rows['sigmoid_mrr_per_query'], saved['sigmoid_mrr_per_query']),
                'Selected validation ranks/ties changed; test remains unopened')
    del rows, validation_shared
    test_shared = shared_source(test_feature_source)
    require(test_shared.digest_kind == 'file_sha256', 'Test shared features must come from a sealed file')
    test, predictions, _ = evaluate(model, data, spec, 'test', clock=clock, feature_source=test_shared)
    save_arrays(out/'test_predictions.npz', predictions)
    # Preserve the final memory and pending-message state for independent replay.
    with (out/'test_end_state.pt').open('xb') as handle:
        torch.save(model.snapshot(), handle)
    result = {'host': report['host'], 'arm': report['arm'], 'seed': report['seed'],
        'runtime': runtime, 'selected_epoch': report['selected_epoch'], 'validation_replay': val,
        'validation_replay_max_abs_logit': difference, 'test': test,
        'test_predictions_sha256': sha(out/'test_predictions.npz'),
        'test_end_state_sha256': sha(out/'test_end_state.pt'), 'test_backpropagation': False,
        'shared_feature_sha256': test_shared.digest, 'prediction_layout': 'score_only_v1_0_1'}
    result['sample_identity_sha256'] = sample_identity
    write_json(out/'REPORT.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('fit', 'evaluate'))
    for name in ('data', 'output', 'spec'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--host', choices=('tgn','graphmixer'))
    parser.add_argument('--arm', choices=('native','raw','hard','equal','soft'))
    parser.add_argument('--seed', type=int); parser.add_argument('--fit', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--feature-source', type=Path)
    parser.add_argument('--validation-feature-source', type=Path)
    parser.add_argument('--test-feature-source', type=Path)
    args = parser.parse_args(); spec = json.loads(args.spec.read_text())
    if args.phase == 'fit':
        require(args.host and args.arm and args.seed is not None, 'Fit identity required')
        run_fit(args.data, args.output, args.host, args.arm, args.seed, spec, args.resume, args.feature_source)
    else:
        require(args.fit is not None, 'Exact selected fit required')
        evaluate_selected(args.data, args.fit, args.output, spec, args.validation_feature_source, args.test_feature_source)


if __name__ == '__main__':
    main()
