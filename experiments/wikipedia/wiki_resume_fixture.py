"""User-run serialization/resume fixture on a handwritten synthetic stream.

No imports create a model. The authoring suite only parses this module. This
fixture is intentionally distinct from a scientific fit and has no real data.
"""
import hashlib
import io
import numpy as np


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def compare_tree(torch, actual, expected, label, statistics):
    """Compare every parameter, buffer, queue, optimizer slot and history ID."""
    if isinstance(expected, torch.Tensor):
        require(isinstance(actual, torch.Tensor), label+': tensor type differs')
        a, b = actual.detach().cpu(), expected.detach().cpu()
        require(a.shape == b.shape and a.dtype == b.dtype, label+': tensor schema differs')
        if b.is_floating_point():
            require(bool(torch.isfinite(a).all() and torch.isfinite(b).all()), label+': nonfinite values')
            error = float((a-b).abs().max()) if a.numel() else 0.
            statistics['maximum_absolute_difference'] = max(statistics['maximum_absolute_difference'], error)
            require(bool(torch.allclose(a, b, atol=2e-6, rtol=2e-5)), label+': floating tensor contents changed')
        else:
            require(torch.equal(a, b), label+': integer or RNG tensor contents changed')
        statistics['tensors_compared'] += 1
    elif isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), label+': mapping keys differ')
        for key in expected:
            compare_tree(torch, actual[key], expected[key], label+'/'+str(key), statistics)
    elif isinstance(expected, (tuple, list)):
        require(type(actual) is type(expected) and len(actual) == len(expected), label+': sequence differs')
        for index, (a, b) in enumerate(zip(actual, expected)):
            compare_tree(torch, a, b, label+'/'+str(index), statistics)
    else:
        require(type(actual) is type(expected) and actual == expected, label+': scalar differs')


def resume_fixture(data, host, arm, spec):
    """Two continuous Adam steps versus one step, serialization, restore, step.

    Calls exactly three disposable optimizer updates. Serialization occurs with
    nonempty pending TGN messages in training mode, not after eval has flushed
    them. Python history lists, tensors, RNG and Adam slots are all included.
    """
    import torch
    from wiki_models import make_model, cpu_tree
    seed = 771103
    require(len(data['src']) >= 9 and int(data['t'][5]) > int(data['t'][4]),
            'Resume fixture requires the declared handwritten stream')

    def step(model, optimizer, begin, end):
        model.train()
        source = np.concatenate((data['src'][begin:end], data['src'][begin:end]))
        positive = data['dst'][begin:end]
        negative = 3+(positive-3+1)%4
        target = np.concatenate((positive, negative))
        qt = np.concatenate((data['t'][begin:end], data['t'][begin:end]))
        p = np.tile(np.asarray([.2, .3, .5], np.float64), (len(source), 1))
        available = np.full(len(source), begin > 0, dtype=bool)
        cutoff = int(data['t'][begin])
        optimizer.zero_grad(set_to_none=True)
        logit = model.score(source, target, qt, p, available, cutoff)
        n = end-begin
        loss = (torch.nn.functional.binary_cross_entropy_with_logits(logit[:n], torch.ones_like(logit[:n]))+
                torch.nn.functional.binary_cross_entropy_with_logits(logit[n:], torch.zeros_like(logit[n:])))
        model.ingest(begin, end)
        loss.backward()
        require(bool(torch.isfinite(loss)) and all(p.grad is None or bool(torch.isfinite(p.grad).all())
                for p in model.parameters()), 'Nonfinite resume fixture loss or gradient')
        optimizer.step()
        model.detach()
        return float(loss.detach().cpu())

    continuous = make_model(data, host, arm, seed, spec)
    optimizer = torch.optim.Adam(continuous.parameters(), lr=float(spec['training']['lr']))
    first_loss = step(continuous, optimizer, 0, 5)
    pending = continuous.assert_pending_devices()['nonempty_messages']
    require(host != 'tgn' or pending > 0, 'Resume fixture failed to retain pending messages')
    snapshot = {'state': continuous.snapshot(), 'optimizer': cpu_tree(optimizer.state_dict()),
                'torch_rng': torch.get_rng_state().clone(),
                'cuda_rng': [v.clone() for v in torch.cuda.get_rng_state_all()]}
    buffer = io.BytesIO()
    torch.save(snapshot, buffer)
    serialized = buffer.getvalue()
    second_loss = step(continuous, optimizer, 5, 8)
    expected = {'state': continuous.snapshot(), 'optimizer': cpu_tree(optimizer.state_dict()),
                'torch_rng': torch.get_rng_state().clone(),
                'cuda_rng': [v.clone() for v in torch.cuda.get_rng_state_all()]}

    resumed = make_model(data, host, arm, seed, spec)
    resumed_optimizer = torch.optim.Adam(resumed.parameters(), lr=float(spec['training']['lr']))
    # Bytes were serialized above by this fixture, not loaded from user archives.
    restored = torch.load(io.BytesIO(serialized), map_location='cpu', weights_only=False)
    resumed.restore(restored['state'])
    # Let Adam restore each slot according to its parameter policy. Moving the
    # entire tree to CUDA would also move its normally CPU step counter.
    resumed_optimizer.load_state_dict(restored['optimizer'])
    torch.set_rng_state(restored['torch_rng'].cpu())
    torch.cuda.set_rng_state_all(restored['cuda_rng'])
    restored_pending = resumed.assert_pending_devices()['nonempty_messages']
    require(restored_pending == pending, 'Restore changed pending-message count')
    resumed_loss = step(resumed, resumed_optimizer, 5, 8)
    actual = {'state': resumed.snapshot(), 'optimizer': cpu_tree(resumed_optimizer.state_dict()),
              'torch_rng': torch.get_rng_state().clone(),
              'cuda_rng': [v.clone() for v in torch.cuda.get_rng_state_all()]}
    statistics = {'maximum_absolute_difference': 0., 'tensors_compared': 0}
    compare_tree(torch, actual, expected, host+'/'+arm+'/resumed_worker_state', statistics)
    require(abs(second_loss-resumed_loss) <= 2e-6+2e-5*abs(second_loss), 'Resumed loss differs')

    # Evaluation flushes the two independently restored pending queues; next
    # scores must still agree rather than merely having the same stored weights.
    continuous.eval(); resumed.eval()
    source = np.asarray([0, 1, 2, 0], np.int64)
    target = np.asarray([3, 4, 5, 6], np.int64)
    qt = np.full(4, int(data['t'][8]), np.int64)
    probability = np.tile(np.asarray([.2, .3, .5]), (4, 1))
    with torch.no_grad():
        a = continuous.score(source, target, qt, probability, np.ones(4, bool), int(qt[0]))
        b = resumed.score(source, target, qt, probability, np.ones(4, bool), int(qt[0]))
    score_error = float((a-b).abs().max().cpu())
    require(bool(torch.allclose(a, b, atol=2e-6, rtol=2e-5)), 'Resumed next-query prediction differs')
    result = {**statistics, 'next_score_max_abs': score_error,
              'first_loss': first_loss, 'continuous_second_loss': second_loss,
              'resumed_second_loss': resumed_loss,
              'pending_messages_at_serialization': pending,
              'pending_messages_after_restore': restored_pending,
              'serialized_bytes': len(serialized),
              'serialized_sha256': hashlib.sha256(serialized).hexdigest(),
              'optimizer_updates': 3, 'real_data_used': False, 'passed': True}
    del continuous, resumed, optimizer, resumed_optimizer
    torch.cuda.empty_cache()
    return result
