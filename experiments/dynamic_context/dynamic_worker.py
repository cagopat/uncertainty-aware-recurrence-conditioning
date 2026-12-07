"""DC1 user-authorized neural training and saved-checkpoint evaluation.

No model is constructed, no checkpoint loaded and no data generated on import.
Each output directory is immutable. Interrupted units restart with the same
seeds in a NEW attempt directory; there is no intra-epoch resume claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np

from dynamic_io import canonical_hash, copy_exact, read_json, require, sha, write_json
from dynamic_models import ARMS, HORIZONS, TGN_ARMS, learned_weight_fingerprint, make_model, masses, records


def load_npz(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), 'Missing or unsafe NPZ: '+str(path))
    with np.load(path, allow_pickle=False) as z:
        return {key: z[key] for key in z.files}


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as handle:
        np.savez_compressed(handle, **arrays)


def cpu_tree(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_tree(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_tree(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(item) for item in value)
    require(value is None or isinstance(value, (str, int, float, bool)), 'Unsupported checkpoint object')
    return value


def save_checkpoint(path, payload):
    import torch
    with Path(path).open('xb') as handle:
        torch.save(payload, handle)


def sigmoid(logits):
    x = np.asarray(logits, dtype=np.float64)
    result = np.empty_like(x)
    positive = x >= 0
    result[positive] = 1./(1.+np.exp(-x[positive]))
    z = np.exp(x[~positive])
    result[~positive] = z/(1.+z)
    require(np.isfinite(result).all() and np.all((result >= 0.) & (result <= 1.)), 'Invalid probability')
    return result


def probability_metrics(probability, labels):
    p, y = np.asarray(probability, dtype=np.float64), np.asarray(labels, dtype=np.float64)
    require(p.shape == y.shape and p.ndim == 2 and p.shape[1] == 8 and np.isin(y, [0., 1.]).all(),
            'Metric labels must align with eight horizons')
    clipped = np.clip(p, 1e-7, 1.-1e-7)
    brier = np.mean((p-y)**2, axis=0)
    logloss = np.mean(-(y*np.log(clipped)+(1.-y)*np.log1p(-clipped)), axis=0)
    return {'horizons': list(HORIZONS), 'brier_by_horizon': brier.tolist(),
            'logloss_by_horizon': logloss.tolist(), 'brier_h1_h8': float(brier.mean()),
            'brier_h5_h8': float(brier[4:].mean()), 'logloss_clip_only': 1e-7}


def predict(model, own, neighbor, probability, batch=64, batch_size=None):
    """Prediction without any labels; does not mutate learned parameters."""
    import torch
    if batch_size is not None:
        batch = batch_size
    require(isinstance(batch, int) and batch > 0, 'Positive prediction batch size required')
    own, neighbor = records(own, 'own'), records(neighbor, 'neighbor')
    require(own.shape == neighbor.shape, 'Observed history shape mismatch')
    probability = masses(probability, len(own))
    before, original_mode = learned_weight_fingerprint(model), model.training
    model.eval()
    logits, guards, first = [], [], None
    try:
        with torch.no_grad():
            for start in range(0, len(own), batch):
                stop = min(start+batch, len(own))
                value, gate = model.forward_batch(own[start:stop], neighbor[start:stop],
                                                  probability[start:stop], HORIZONS)
                require(gate is None and tuple(value.shape) == (stop-start, 8), 'Undeclared decoder output')
                logits.append(value.detach().cpu().numpy().astype(np.float32, copy=True))
                guards.append({'start': start, 'stop': stop, **model.last_report})
                if first is None:
                    first = {key: np.asarray(value).copy() for key, value in model.last_arrays.items()}
    finally:
        model.train(original_mode)
    require(learned_weight_fingerprint(model) == before, 'Prediction modified learned parameters')
    logits = np.concatenate(logits)
    require(logits.shape == (len(own), 8) and np.isfinite(logits).all(), 'Invalid saved logits')
    output = sigmoid(logits)
    return {'logits': logits, 'probability': output, 'guards': guards, 'first_arrays': first,
            'learned_parameter_sha256': before,
            'h_plus_4_probability_difference_diagnostic_only': float(np.max(np.abs(output[:, :4]-output[:, 4:])))}


def training_inputs(blockdir):
    root = Path(blockdir)
    train, val, period = load_npz(root/'train.npz'), load_npz(root/'val.npz'), load_npz(root/'PERIOD_INPUTS.npz')
    output = {}
    for name, data, count in [('train', train, 2048), ('val', val, 512)]:
        require(all(key in data for key in ('own', 'neighbor', 'labels')), 'Missing declared '+name+' fields')
        own, neighbor = records(data['own'], name+' own'), records(data['neighbor'], name+' neighbor')
        labels = np.asarray(data['labels'])
        require(own.shape == neighbor.shape == (count, 16) and labels.shape == (count, 8)
                and labels.dtype.kind in 'biuf' and np.isin(labels, [0, 1]).all(),
                'Locked '+name+' shape/labels differ')
        require(name in period, 'Missing fitted-period input '+name)
        output[name] = {'own': own, 'neighbor': neighbor,
                        'labels': labels.astype(np.float32), 'mass': masses(period[name], count)}
    require((root/'HMM.json').is_file(), 'Missing fitted HMM source record')
    hashes = {name: sha(root/name) for name in ('train.npz', 'val.npz', 'PERIOD_INPUTS.npz', 'HMM.json')}
    return output, hashes


def train(blockdir, out, arm, seed, batch_seed, device='cuda'):
    """Run one complete locked fit. Call only after session freeze/approval."""
    import torch
    require(arm in ARMS, 'Unknown neural arm')
    require(isinstance(seed, int) and isinstance(batch_seed, int), 'Integer named seeds required')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    require(not out.is_symlink() and not any(out.iterdir()), 'Training output must be a new empty attempt directory')
    data, hashes = training_inputs(blockdir)
    model = make_model(arm, seed, device)
    initial_hash = learned_weight_fingerprint(model)
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                 lr=.001, betas=(.9, .999), eps=1e-8, weight_decay=0.)
    identity = {'study': 'DC1', 'version': '1.0.1', 'arm': arm, 'model_seed': seed,
                'batch_seed': batch_seed, 'input_hashes': hashes,
                'initial_parameter_sha256': initial_hash,
                'training_horizons': list(HORIZONS), 'epochs': 16, 'updates_per_epoch': 32,
                'batch_size': 64, 'selection': 'final_epoch16_no_validation_selection'}
    write_json(out/'IDENTITY.json', identity)
    history = []
    start_all = time.monotonic()
    for epoch in range(1, 17):
        epoch_start = time.monotonic()
        order = np.random.Generator(np.random.PCG64(batch_seed+epoch)).permutation(2048).astype(np.int64).reshape(32, 64)
        losses, norms, guards = [], [], []
        model.train()
        for indices in order:
            optimizer.zero_grad(set_to_none=True)
            logits, gate = model.forward_batch(data['train']['own'][indices], data['train']['neighbor'][indices],
                                               data['train']['mass'][indices], HORIZONS)
            require(gate is None and tuple(logits.shape) == (64, 8), 'Training horizon/shape mismatch')
            if epoch == 1 and not losses:
                save_npz(out/'FIRST_TRAINING_INPUTS.npz', batch_indices=indices,
                         **{key: np.asarray(value).copy() for key, value in model.last_arrays.items()})
            target = torch.as_tensor(data['train']['labels'][indices], device=device, dtype=torch.float32)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target)
            require(bool(torch.isfinite(loss)), 'Nonfinite BCE; preserve failed attempt')
            loss.backward()
            require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()), 'Nonfinite neural gradient')
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            require(bool(torch.isfinite(norm)), 'Nonfinite gradient norm')
            optimizer.step()
            require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), 'Nonfinite trained parameter')
            losses.append(float(loss.detach().cpu()))
            norms.append(float(norm.detach().cpu()))
            guards.append(model.last_report)
        epoch_root = out/f'epoch_{epoch:03d}'
        epoch_root.mkdir()
        save_npz(epoch_root/'BATCH_ORDER.npz', indices=order)
        checkpoint = {'identity': identity, 'epoch': epoch, 'model': cpu_tree(model.state_dict()),
                      'optimizer': cpu_tree(optimizer.state_dict()), 'torch_rng': torch.get_rng_state().cpu(),
                      'cuda_rng': [s.cpu() for s in torch.cuda.get_rng_state_all()] if str(device).startswith('cuda') else [],
                      'batch_seed_this_epoch': batch_seed+epoch,
                      'randomness': 'Torch initialized by fixed seed; per-epoch pure PCG64 order; no dropout',
                      'persistent_memory_required': False}
        save_checkpoint(epoch_root/'checkpoint.pt', checkpoint)
        record = {'arm': arm, 'epoch': epoch, 'updates': 32, 'cumulative_updates': 32*epoch,
                  'motif_presentations': 2048, 'target_presentations': 16384,
                  'mean_BCE': float(np.mean(losses)), 'batch_BCE': losses,
                  'max_preclip_gradient_norm': float(np.max(norms)),
                  'schedule_sha256': sha(epoch_root/'BATCH_ORDER.npz'),
                  'order_canonical_sha256': canonical_hash(order.tolist()),
                  'checkpoint_sha256': sha(epoch_root/'checkpoint.pt'),
                  'parameter_sha256': learned_weight_fingerprint(model),
                  'elapsed_seconds': time.monotonic()-epoch_start}
        history.append(record)
        write_json(epoch_root/'REPORT.json', record)
        write_json(epoch_root/'GUARDS.json', guards)
        print(json.dumps({key: value for key, value in record.items() if key != 'batch_BCE'}), flush=True)
    require(len(history) == 16 and sum(row['updates'] for row in history) == 512, 'Training budget mismatch')
    copy_exact(out/'epoch_016/checkpoint.pt', out/'final.pt')
    # Validation is inspected once AFTER all updates and final selection. It
    # cannot choose an epoch, learning rate, architecture or additional budget.
    validation = predict(model, data['val']['own'], data['val']['neighbor'], data['val']['mass'])
    save_npz(out/'VALIDATION_PREDICTIONS.npz', logits=validation['logits'], probability=validation['probability'],
             labels=data['val']['labels'])
    save_npz(out/'FIRST_VALIDATION_INPUTS.npz', **validation['first_arrays'])
    write_json(out/'VALIDATION_GUARDS.json', validation['guards'])
    validation_metrics = probability_metrics(validation['probability'], data['val']['labels'])
    write_json(out/'TRAINING.json', {'epochs': history, 'validation_after_final_only': validation_metrics,
                                    'validation_used_for_selection': False})
    result = {'complete': True, **identity, 'parameter_counts': model.parameter_counts(),
              'checkpoint_sha256': sha(out/'final.pt'), 'trained_parameter_sha256': learned_weight_fingerprint(model),
              'first_training_inputs_sha256': sha(out/'FIRST_TRAINING_INPUTS.npz'),
              'total_updates': 512, 'target_presentations': 262144,
              'validation': validation_metrics, 'validation_used_for_selection': False,
              'test_labels_used': False, 'resumed_epochs': 0, 'retry_policy': 'whole new immutable attempt with same seeds',
              'functional_TGN_history_rebuilt_per_minibatch': arm in TGN_ARMS,
              'elapsed_seconds': time.monotonic()-start_all,
              'HMM_state_posterior_or_direct_probability_input': False}
    write_json(out/'REPORT.json', result)
    return result


def load_model(trainout, device='cuda'):
    """Load only an authenticated user-produced DC1 final state dictionary."""
    import torch
    root = Path(trainout)
    report, identity = read_json(root/'REPORT.json'), read_json(root/'IDENTITY.json')
    require(report['complete'] and report['checkpoint_sha256'] == sha(root/'final.pt') and
            report['selection'] == 'final_epoch16_no_validation_selection', 'Invalid final training receipt')
    saved = torch.load(root/'final.pt', map_location='cpu', weights_only=True)
    require(saved['identity'] == identity and saved['epoch'] == 16, 'Checkpoint identity/epoch mismatch')
    model = make_model(identity['arm'], int(identity['model_seed']), device)
    model.load_state_dict(saved['model'], strict=True)
    require(learned_weight_fingerprint(model) == report['trained_parameter_sha256'], 'Loaded parameters differ from receipt')
    model.eval()
    return model


def evaluate_checkpoint(trainout, own, neighbor, probability, out, device='cuda'):
    """Write predictions without labels; session owns all-40-fit barrier."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    require(not out.is_symlink() and not any(out.iterdir()), 'Evaluation output must be new and empty')
    model = load_model(trainout, device)
    result = predict(model, own, neighbor, probability)
    save_npz(out/'PREDICTIONS.npz', logits=result['logits'], probability=result['probability'])
    save_npz(out/'FIRST_INPUTS.npz', **result['first_arrays'])
    write_json(out/'GUARDS.json', result['guards'])
    report = {'complete': True, 'arm': model.dc1_arm, 'rows': len(own), 'horizons': list(HORIZONS),
              'checkpoint_sha256': sha(Path(trainout)/'final.pt'),
              'learned_parameter_sha256': result['learned_parameter_sha256'],
              'prediction_sha256': sha(out/'PREDICTIONS.npz'),
              'h_plus_4_probability_difference_diagnostic_only': result['h_plus_4_probability_difference_diagnostic_only'],
              'labels_consumed_by_predictor': False, 'four_step_equality_required': False}
    write_json(out/'REPORT.json', report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['train', 'preflight'])
    parser.add_argument('--work', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--batch-seed', type=int)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    if args.phase == 'preflight':
        from dynamic_models import preflight_fixture
        write_json(args.out, preflight_fixture(args.device))
    else:
        require(args.work is not None and args.arm is not None and args.seed is not None and args.batch_seed is not None,
                'Training requires exact work, arm and named seeds')
        train(args.work, args.out, args.arm, args.seed, args.batch_seed, args.device)


if __name__ == '__main__':
    main()
