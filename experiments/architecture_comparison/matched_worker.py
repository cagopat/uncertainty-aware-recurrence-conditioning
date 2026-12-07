"""Explicitly user-authorized Colab workers. Importing never runs science."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import time
import numpy as np
from matched_data import (ARMS, ARCHITECTURES, BLOCKS, TUNING_BLOCKS, assets, calibrate,
                          canonical_hash, load_npz, model_seed, parse_fit, read_json,
                          require, schedule, schedule_hash, sha, test_assets, write_json)


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(cpu_tree(item) for item in value)
    require(value is None or isinstance(value, (str, int, float, bool)), 'Unsupported checkpoint field')
    return value


def _load_train(path, size):
    data = load_npz(path)
    require(set(data) == {'own', 'neighbor', 'masses', 'labels', 'pair_index'}, 'Undeclared training inputs')
    require(data['own'].dtype == data['neighbor'].dtype == bool and
            data['own'].shape == data['neighbor'].shape == (size, 16), 'History layout changed')
    require(data['labels'].shape == (size, 4) and np.isin(data['labels'], [0, 1]).all(), 'Training label contract changed')
    require(np.array_equal(data['pair_index'], np.arange(size)), 'Pair identity changed')
    return data


def score_model(model, data, horizons, device, batch_size=64):
    import torch
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, len(data['own']), batch_size):
            sl = slice(start, start + batch_size)
            logits, extra = model.forward_batch(data['own'][sl], data['neighbor'][sl], data['masses'][sl], horizons)
            require(extra is None and tuple(logits.shape) == (len(data['own'][sl]), len(horizons)), 'Scoring output layout changed')
            require(bool(torch.isfinite(logits).all()), 'Nonfinite neural score')
            scores.append(logits.detach().cpu().numpy())
    logits = np.concatenate(scores)
    # Stable float64 sigmoid; direct-logit and probability ranking both saved.
    probabilities = np.empty_like(logits, dtype=np.float64)
    positive = logits >= 0
    probabilities[positive] = 1 / (1 + np.exp(-logits[positive].astype(np.float64)))
    e = np.exp(logits[~positive].astype(np.float64))
    probabilities[~positive] = e / (1 + e)
    return logits, probabilities


def _restore_epochs(output, resume, identity, maximum=32):
    """Only hash-sealed contiguous epochs can be resumed; failures stay intact."""
    output, resume = Path(output), Path(resume) if resume else Path(output)
    latest = None
    for epoch in range(1, maximum + 1):
        source = resume / 'epochs' / f'epoch_{epoch:03d}'
        receipt = source / 'COMPLETE.json'
        if not receipt.is_file():
            require(not any((resume / 'epochs' / f'epoch_{later:03d}' / 'COMPLETE.json').exists()
                            for later in range(epoch + 1, maximum + 1)), 'Noncontiguous saved epochs')
            break
        record = read_json(receipt)
        require(record['identity'] == identity and record['epoch'] == epoch, 'Checkpoint identity mismatch')
        require(set(record['files']) == {'CHECKPOINT.pt', 'TRAINING.json'}, 'Incomplete checkpoint hash manifest')
        for name, expected in record['files'].items():
            require(name in ('CHECKPOINT.pt', 'TRAINING.json') and sha(source / name) == expected,
                    'Checkpoint checksum mismatch')
        target = output / 'epochs' / source.name
        if source.resolve() != target.resolve():
            require(not target.exists(), 'Resume target already exists')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, target)
        latest = target
    return latest


def train(output, assets_dir, fit, spec, lr, device='cuda', resume_dir=None):
    import torch
    from matched_models import make_model, fingerprint
    from matched_analysis import metrics
    output, assets_dir = Path(output), Path(assets_dir)
    output.mkdir(parents=True, exist_ok=True)
    block, architecture, arm, lr_index = parse_fit(fit)
    rates = spec.get('learning_rates', [.0003, .001, .003])
    require(float(lr) in rates, 'Undeclared learning rate')
    require(lr_index is None or rates[lr_index] == float(lr), 'Tuning learning-rate identity differs')
    require(torch.cuda.is_available() and str(device).startswith('cuda'), 'CUDA required for matched neural training')
    torch.set_num_threads(int(spec.get('threads', 2)))
    training = _load_train(assets_dir / 'TRAIN.npz', 2048)
    validation = _load_train(assets_dir / 'VALIDATION.npz', 512)
    mseed = model_seed(spec, block, architecture)
    model = make_model(architecture, arm, mseed, device)
    init_hash = fingerprint(model)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=float(lr), betas=(.9, .999), eps=1e-8, weight_decay=0.)
    identity = dict(spec_sha256=canonical_hash(spec), fit=fit, learning_rate=float(lr), model_seed=mseed,
                    assets_sha256=sha(assets_dir / 'TRAIN.npz'), validation_sha256=sha(assets_dir / 'VALIDATION.npz'),
                    initialization_sha256=init_hash)
    latest = _restore_epochs(output, resume_dir, identity)
    history, start_epoch = [], 1
    if latest is not None:
        state = torch.load(latest / 'CHECKPOINT.pt', map_location=device, weights_only=True)
        require(state['identity'] == identity, 'Restored checkpoint identity changed')
        model.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng'].cpu())
        torch.cuda.set_rng_state_all([item.cpu() for item in state['cuda_rng']])
        history = read_json(latest / 'TRAINING.json')['epochs']
        start_epoch = state['epoch'] + 1
        require(len(history) == state['epoch'], 'Restored training history differs')
        print(json.dumps(dict(fit=fit, restored_epoch=state['epoch'])), flush=True)
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, 33):
        torch.cuda.synchronize(); began = time.monotonic()
        model.train()
        batches, losses, gradient_norms = schedule(spec, block, epoch), [], []
        for indices in batches:
            optimizer.zero_grad(set_to_none=True)
            logits, extra = model.forward_batch(training['own'][indices], training['neighbor'][indices],
                                                training['masses'][indices], [1, 2, 3, 4])
            require(extra is None and tuple(logits.shape) == (64, 4), 'Training output layout changed')
            target = torch.as_tensor(training['labels'][indices], dtype=torch.float32, device=device)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            require(bool(torch.isfinite(loss)), 'Nonfinite training loss')
            loss.backward()
            require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in parameters), 'Nonfinite gradient')
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
            require(bool(torch.isfinite(norm)), 'Nonfinite gradient norm')
            optimizer.step()
            require(all(bool(torch.isfinite(p).all()) for p in parameters), 'Nonfinite learned parameter')
            losses.append(float(loss.detach().cpu())); gradient_norms.append(float(norm.detach().cpu()))
        torch.cuda.synchronize()
        record = dict(epoch=epoch, updates=32, cumulative_updates=32*epoch, train_mean_bce=float(np.mean(losses)),
                      batch_losses=losses, maximum_preclip_gradient_norm=max(gradient_norms),
                      schedule_sha256=schedule_hash(batches), training_seconds=time.monotonic()-began,
                      validation_brier=None, validation_seconds=0.)
        if epoch in (8, 16, 24, 32):
            torch.cuda.synchronize(); validation_started = time.monotonic()
            before = fingerprint(model)
            _, probability = score_model(model, validation, [1, 2, 3, 4], device)
            require(fingerprint(model) == before, 'Validation modified learned parameters')
            record['validation_brier'] = metrics(validation['labels'], probability)['brier']
            record['validation_metrics'] = metrics(validation['labels'], probability)
            torch.cuda.synchronize()
            record['validation_seconds'] = time.monotonic()-validation_started
        history.append(record)
        epoch_dir = output / 'epochs' / f'epoch_{epoch:03d}'
        require(not epoch_dir.exists(), 'Refuse to overwrite checkpoint evidence')
        epoch_dir.mkdir(parents=True)
        state = dict(identity=identity, epoch=epoch, model=cpu_tree(model.state_dict()), optimizer=cpu_tree(optimizer.state_dict()),
                     torch_rng=torch.get_rng_state().cpu(), cuda_rng=[r.cpu() for r in torch.cuda.get_rng_state_all()])
        torch.save(state, epoch_dir / 'CHECKPOINT.pt')
        write_json(epoch_dir / 'TRAINING.json', dict(epochs=history))
        write_json(epoch_dir / 'COMPLETE.json', dict(identity=identity, epoch=epoch,
                   files={name: sha(epoch_dir / name) for name in ('CHECKPOINT.pt', 'TRAINING.json')}))
        print(json.dumps(dict(fit=fit, epoch=epoch, updates=32*epoch, mean_bce=record['train_mean_bce'],
                              validation_brier=record['validation_brier'], seconds=record['training_seconds'])), flush=True)
    final = output / 'epochs' / 'epoch_032' / 'CHECKPOINT.pt'
    require(final.is_file() and len(history) == 32, 'Final-epoch checkpoint missing')
    shutil.copyfile(final, output / 'model.pt')
    write_json(output / 'TRAINING.json', dict(epochs=history))
    write_json(output / 'REPORT.json', dict(phase='train', fit=fit, block=block, architecture=architecture, arm=arm,
               lr=float(lr), learning_rate=float(lr), epoch=32, total_updates=1024,
               validation_brier=history[-1]['validation_brier'], initialization_sha256=init_hash,
               learned_parameters_sha256=fingerprint(model), trainable_parameters=sum(p.numel() for p in parameters),
               checkpoint_sha256=sha(output / 'model.pt'), assets_sha256=identity['assets_sha256'],
               training_seconds=sum(row['training_seconds'] for row in history),
               validation_seconds=sum(row['validation_seconds'] for row in history),
               peak_cuda_allocated_bytes=int(torch.cuda.max_memory_allocated()),
               checkpoint_selection='final_epoch_32_only', test_observed=False))


def select_rates(output, tuning_dirs, spec):
    """Select one LR per architecture from both development blocks/all arms."""
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    rows = [read_json(Path(path) / 'REPORT.json') for path in tuning_dirs]
    expected = {f'{b}__{a}__{arm}__lr{i}' for b in TUNING_BLOCKS for a in ARCHITECTURES for arm in ARMS for i in range(3)}
    require(len(rows) == 48 and {row['fit'] for row in rows} == expected, 'Selection requires all 48 unique tuning fits')
    selected, detail = {}, {}
    rates = spec.get('learning_rates', [.0003, .001, .003])
    for architecture in ARCHITECTURES:
        candidates = []
        for lr in rates:
            subset = [r for r in rows if r['architecture'] == architecture and r['learning_rate'] == lr]
            require(len(subset) == 8 and all(np.isfinite(r['validation_brier']) for r in subset), 'Missing tuning cell')
            candidates.append(dict(learning_rate=lr, validation_brier=float(np.mean([r['validation_brier'] for r in subset])),
                                   fit_values={r['fit']: r['validation_brier'] for r in subset}))
        best = min(candidates, key=lambda row: (row['validation_brier'], row['learning_rate']))
        selected[architecture], detail[architecture] = best['learning_rate'], candidates
    result = dict(learning_rates=selected, candidates=detail, criterion='Mean h1-h4 validation Brier over 4 arms and 2 disjoint development blocks; exact ties smaller LR',
                  selected_epoch=32, test_access=False, inputs=[dict(path=str(p), sha256=sha(Path(p)/'REPORT.json')) for p in tuning_dirs])
    write_json(output / 'SELECTED_RATES.json', result)
    write_json(output / 'REPORT.json', dict(phase='select', learning_rates=selected, selection_sha256=sha(output/'SELECTED_RATES.json')))


def evaluate(output, test_dir, checkpoint, fit, spec, device='cuda', assets_dir=None):
    import torch
    from matched_models import make_model, fingerprint
    from matched_analysis import metrics, auc, average_precision
    block, architecture, arm, index = parse_fit(fit)
    require(block in BLOCKS and index is None, 'Only final main fits may be evaluated')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    data = load_npz(Path(test_dir) / 'TEST.npz')
    require(data['labels'].shape == (4096, 8), 'Test size/horizons differ')
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    require(state['epoch'] == 32 and state['identity']['fit'] == fit and state['identity']['spec_sha256'] == canonical_hash(spec),
            'Wrong final checkpoint')
    model = make_model(architecture, arm, model_seed(spec, block, architecture), device)
    model.load_state_dict(state['model'], strict=True)
    before = fingerprint(model)
    torch.cuda.synchronize(); started = time.monotonic()
    logits, probability = score_model(model, data, list(range(1, 9)), device)
    torch.cuda.synchronize(); elapsed = time.monotonic() - started
    require(fingerprint(model) == before, 'Evaluation changed parameters')
    if arm != 'raw':
        require(np.allclose(probability[:, :4], probability[:, 4:], atol=1e-5, rtol=0), 'Imposed four-step phase symmetry failed')
    np.savez_compressed(output / 'PREDICTIONS.npz', **data, logits=logits, probability=probability)
    primary = metrics(data['labels'][:, 4:], probability[:, 4:])
    ranking = {}
    for h in range(8):
        label, p, z = data['labels'][:, h], probability[:, h], logits[:, h]
        ranking[str(h+1)] = dict(probability_auc=auc(label, p), logit_auc=auc(label, z),
                                 probability_ap=average_precision(label, p), logit_ap=average_precision(label, z),
                                 probability_exact_zero=int((p == 0).sum()), probability_exact_one=int((p == 1).sum()),
                                 probability_unique_scores=int(len(np.unique(p))), logit_unique_scores=int(len(np.unique(z))))
    write_json(output / 'REPORT.json', dict(phase='evaluate', fit=fit, block=block, architecture=architecture, arm=arm,
               checkpoint_sha256=sha(checkpoint), test_sha256=sha(Path(test_dir)/'TEST.npz'),
               initialization_sha256=state['identity']['initialization_sha256'],
               model_seed=state['identity']['model_seed'], learning_rate=state['identity']['learning_rate'],
               training_assets_sha256=state['identity']['assets_sha256'],
               prediction_sha256=sha(output/'PREDICTIONS.npz'), primary=primary, parameters_unchanged=True,
               ranking_representation_check=ranking,
               evaluation_seconds=elapsed, candidate_horizon_scores=4096*8,
               predictions_per_second=4096*8/elapsed, test_updates=0))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', required=True, choices=['calibrate', 'assets', 'train', 'test', 'evaluate', 'select', 'analyze'])
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--spec', required=True, type=Path)
    for name in ('block', 'fit', 'device'):
        parser.add_argument('--' + name, default='cuda' if name == 'device' else None)
    for name in ('calibration', 'assets', 'test', 'checkpoint', 'resume'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--lr', type=float)
    for name in ('input', 'evaluation', 'test-dir'):
        parser.add_argument('--' + name, action='append', type=Path, default=[])
    args = parser.parse_args(); spec = read_json(args.spec)
    if args.phase == 'calibrate': calibrate(args.output, args.block, spec)
    elif args.phase == 'assets': assets(args.output, args.calibration, args.block, spec)
    elif args.phase == 'test': test_assets(args.output, args.calibration, args.block, spec)
    elif args.phase == 'train': train(args.output, args.assets, args.fit, spec, args.lr, args.device, args.resume)
    elif args.phase == 'evaluate': evaluate(args.output, args.test, args.checkpoint, args.fit, spec, args.device, args.assets)
    elif args.phase == 'select': select_rates(args.output, args.input, spec)
    else:
        from matched_analysis import analyze
        analyze(args.output, args.evaluation, spec)


if __name__ == '__main__':
    main()
