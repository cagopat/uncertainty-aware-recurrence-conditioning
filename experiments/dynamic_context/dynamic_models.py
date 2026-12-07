"""DC1 neural interfaces; import does not construct or execute a model.

The TGN is the authenticated functional GJ1 host, with a new query-only
constant-norm representation adapter. All neural arms receive the same two
fitted period masses as decoder metadata, never the HMM state posterior or
direct forecast. Scientific construction/forward is user-run Colab only.
"""
from __future__ import annotations

import importlib
from pathlib import Path
import sys
from types import MethodType

import numpy as np
from dynamic_numeric import canonical_period_masses


ARMS = ('tgn_raw', 'tgn_hard', 'tgn_soft', 'mlp', 'gru')
TGN_ARMS = ARMS[:3]
TIMES = np.arange(80, 96, dtype=np.int64)
HORIZONS = tuple(range(1, 9))
EXPECTED_PARAMETERS = {'tgn_raw': 50434, 'tgn_hard': 50434,
                       'tgn_soft': 50434, 'mlp': 13825, 'gru': 6273}


def require(value, message):
    if not bool(value):
        raise RuntimeError(message)


def records(value, label):
    a = np.asarray(value)
    require(a.dtype == bool and a.ndim == 2 and a.shape[1] == 16 and len(a),
            label + ' must be nonempty Boolean N x 16')
    return a.copy()


def masses(value, count):
    return canonical_period_masses(value, count)


def horizons(value):
    a = np.asarray(value)
    require(a.ndim == 1 and a.dtype.kind in 'iu' and len(a) and
            len(np.unique(a)) == len(a) and np.all((a >= 1) & (a <= 8)),
            'Horizons must be unique integers in 1..8')
    return a.astype(np.int64)


def metadata(own, neighbor, probability, horizon_values):
    own, neighbor = records(own, 'own'), records(neighbor, 'neighbor')
    require(own.shape == neighbor.shape, 'Observed stream shapes differ')
    probability, h = masses(probability, len(own)), horizons(horizon_values)
    value = np.zeros((len(own), len(h), 6), dtype=np.float32)
    value[:, :, 0] = h[None] / 8.
    value[:, :, 1:3] = probability[:, None].astype(np.float32)
    value[:, :, 3] = own.sum(axis=1)[:, None] / 16.
    value[:, :, 4] = neighbor.sum(axis=1)[:, None] / 16.
    last = np.max(np.where(own, TIMES[None], 79), axis=1)
    value[:, :, 5] = (95-last)[:, None] / 16.
    require(np.isfinite(value).all(), 'Nonfinite observed metadata')
    return value


def query_phase(horizon_values):
    q = 95 + horizons(horizon_values)
    result = []
    for period in (2, 4):
        angle = 2.*np.pi*(np.remainder(q, period)/period)
        result.extend((np.cos(angle), np.sin(angle)))
    return np.stack(result, axis=-1).astype(np.float32)


def pack(own, neighbor, probability, horizon_values):
    """Exact event identities expected from the unchanged canonical sampler."""
    own, neighbor = records(own, 'own'), records(neighbor, 'neighbor')
    require(own.shape == neighbor.shape, 'Observed stream shapes differ')
    probability, h = masses(probability, len(own)), horizons(horizon_values)
    count = len(own)*len(h)*3
    out = {'motif_index': np.empty(count, np.int64),
           'node_role': np.empty(count, np.int8),
           'horizon': np.empty(count, np.int8),
           'query_node_ids': np.empty(count, np.int64),
           'query_times': np.empty(count, np.float64),
           'neighbor_node_ids': np.zeros((count, 32), np.int64),
           'event_times': np.zeros((count, 32), np.int16),
           'event_stream': np.full((count, 32), -1, np.int8),
           'valid': np.zeros((count, 32), bool)}
    row = 0
    for i in range(len(own)):
        role_events = []
        for role in range(3):
            events = []
            if role in (0, 1):
                events.extend((int(t), 0, 1 if role == 0 else 0) for t in TIMES[own[i]])
            if role in (1, 2):
                events.extend((int(t), 1, 2 if role == 1 else 1) for t in TIMES[neighbor[i]])
            events.sort(key=lambda x: (x[0], x[1]))
            require(len(events) <= 32, 'DC1 neighbor truncation is forbidden')
            role_events.append(events)
        for horizon in h:
            for role, events in enumerate(role_events):
                out['motif_index'][row] = i
                out['node_role'][row] = role
                out['horizon'][row] = horizon
                out['query_node_ids'][row] = 3*i + role + 1
                out['query_times'][row] = 95+horizon
                for slot, (t, stream, other) in enumerate(events, start=32-len(events)):
                    out['neighbor_node_ids'][row, slot] = 3*i+other+1
                    out['event_times'][row, slot] = t
                    out['event_stream'][row, slot] = stream
                    out['valid'][row, slot] = True
                row += 1
    out['period_mass'] = probability[out['motif_index']]
    out['cutoff_age'] = np.where(out['valid'], 95-out['event_times'], 0).astype(np.float32)
    lag = out['query_times'][:, None]-out['event_times']
    phase = []
    for period in (2, 4):
        angle = 2.*np.pi*(np.remainder(lag, period)/period)
        phase.extend((np.where(out['valid'], np.cos(angle), 0.),
                      np.where(out['valid'], np.sin(angle), 0.)))
    out['phase_channels'] = np.stack(phase, axis=-1).astype(np.float32)
    return out


def phase_bank(channels, probability, arm):
    require(arm in ('tgn_hard', 'tgn_soft'), 'Phase bank only applies to phase arms')
    probability = masses(probability, len(channels))
    if arm == 'tgn_hard':
        weights = np.zeros_like(probability)
        weights[np.arange(len(weights)), np.argmax(probability, axis=1)] = 1.
    else:
        weights = probability/np.linalg.norm(probability, axis=1, keepdims=True)
    weighted = (channels.astype(np.float64)*np.repeat(weights, 2, axis=1)[:, None]).astype(np.float32)
    return np.tile(weighted, (1, 1, 4)), weights


def inherited_module():
    root = Path(__file__).resolve().parent/'inherited'
    require((root/'tgn_host.py').is_file(), 'Authenticated functional TGN host is missing')
    if str(root) not in sys.path:
        sys.path.append(str(root))
    module = importlib.import_module('tgn_host')
    require(Path(module.__file__).resolve() == root/'tgn_host.py', 'Another GJ1 host was imported')
    return module


def learned_weight_fingerprint(model):
    return inherited_module().learned_weight_fingerprint(model)


class QueryContext:
    def __init__(self, model, own, neighbor, probability, horizon_values):
        self.model = model
        self.arrays = pack(own, neighbor, probability, horizon_values)
        self.calls = 0
        self.report = None

    def apply(self, neighbor_delta_times, neighbor_time_features, neighbor_edge_features,
              neighbor_node_ids, query_node_ids=None, query_times=None,
              neighbor_edge_ids=None, layer=0):
        import torch
        self.calls += 1
        a = self.arrays
        require(self.calls == 1 and layer == 1, 'Exactly one layer-one query hook required')
        require(np.array_equal(query_node_ids, a['query_node_ids']) and
                np.array_equal(query_times, a['query_times']) and
                np.array_equal(neighbor_node_ids, a['neighbor_node_ids']), 'Query/sampler identity changed')
        require(np.array_equal(np.asarray(query_times)[:, None]-np.asarray(neighbor_delta_times),
                               a['event_times']), 'Historical occurrence or padding changed')
        require(neighbor_edge_ids is not None and np.array_equal(np.asarray(neighbor_edge_ids)>0, a['valid']),
                'Event-validity mask changed')
        t, e = neighbor_time_features, neighbor_edge_features
        require(t.shape[-1] == 16 and t.shape[:2] == a['valid'].shape and
                t.dtype == e.dtype == torch.float32 and t.device == e.device, 'Unexpected query tensor layout')
        valid = torch.as_tensor(a['valid'], device=t.device)
        if self.model.dc1_arm == 'tgn_raw':
            norms = torch.linalg.vector_norm(t, dim=-1, keepdim=True)
            require(bool(torch.all(norms[valid] > 1e-12)), 'Raw encoder has zero valid feature norm; no silent fallback')
            safe = torch.where(valid[..., None], norms, torch.ones_like(norms))
            bank = torch.where(valid[..., None], 2.*t/safe, torch.zeros_like(t))
            a['raw_encoder_input'] = t.detach().cpu().numpy()
            a['effective_period_weights'] = np.zeros_like(a['period_mass'])
        else:
            bank_np, weights = phase_bank(a['phase_channels'], a['period_mass'], self.model.dc1_arm)
            bank = torch.as_tensor(bank_np, device=t.device)
            a['effective_period_weights'] = weights
        cutoff = self.model.host.time_encoder(torch.as_tensor(a['cutoff_age'], device=t.device))
        mixed = self.model.dc1_query_fusion(torch.cat([bank, cutoff], dim=-1))
        transformed = torch.where(valid[..., None], mixed, t)
        require(torch.equal(transformed[~valid], t[~valid]), 'Padding features changed')
        require(bool(torch.isfinite(transformed).all()), 'Nonfinite query features')
        norm = bank.detach().norm(dim=-1).cpu().numpy()
        difference = np.abs(norm[a['valid']]-2.)
        require(not difference.size or np.max(difference) <= 2e-6, 'Pre-fusion bank norm differs from two')
        a['query_bank'] = bank.detach().cpu().numpy()
        a['query_input_norm'] = norm
        a['cutoff_features'] = cutoff.detach().cpu().numpy()
        a['output_time_features'] = transformed.detach().cpu().numpy()
        self.report = {'arm': self.model.dc1_arm, 'hook_calls': 1,
                       'padding_unchanged': True, 'edge_features_unscaled': True,
                       'query_bank_norm': 2., 'maximum_bank_norm_error': float(difference.max()) if difference.size else 0.,
                       'empty_query_rows': int((~a['valid'].any(axis=1)).sum()),
                       'raw_horizon_exposed': True, 'fitted_period_masses_exposed_in_all_decoders': True,
                       'HMM_state_posterior_exposed': False, 'direct_forecast_exposed': False,
                       'historical_message_route_changed': False,
                       'shared_encoder_parameters_may_coadapt': True,
                       'query_count': len(a['query_times']), 'observations_after_cutoff': 0}
        return transformed, e


def make_model(arm, seed, device='cuda'):
    """Explicit Colab-only constructor. Module import never calls it."""
    require(arm in ARMS, 'Unknown DC1 neural arm')
    source = inherited_module()
    if arm in TGN_ARMS:
        model = source.make_model('native', seed, device)
        import torch
        model.dc1_query_fusion = torch.nn.Linear(32, 16, bias=True).to(device)
        with torch.no_grad():
            model.dc1_query_fusion.weight.copy_(torch.cat([.5*torch.eye(16), .5*torch.eye(16)], dim=1).to(device))
            model.dc1_query_fusion.bias.zero_()
        host = importlib.import_module('train.models.MemoryModel')
        expected = Path(source.__file__).resolve().parent/'runtime/train/models/MemoryModel.py'
        require(Path(host.__file__).resolve() == expected, 'Another temporal host was imported')
        original_hook, original_metadata = host._keat_apply, source.recurrence_inputs
        original_forward = model.forward_batch
        model.dc1_arm = arm
        model.last_report = model.last_arrays = None

        def forward_batch(self, own, neighbor, probability, horizon_values=HORIZONS):
            own, neighbor = records(own, 'own'), records(neighbor, 'neighbor')
            probability, h = masses(probability, len(own)), horizons(horizon_values)
            meta = metadata(own, neighbor, probability, h)
            require(host._keat_apply is original_hook and source.recurrence_inputs is original_metadata,
                    'Another query adapter is active; use isolated sequential workers')
            context = QueryContext(self, own, neighbor, probability, h)

            def scoped_metadata(*args, **kwargs):
                return meta.copy(), np.zeros((len(own), len(h), 2), dtype=np.float32)

            self.last_report = self.last_arrays = None
            host._keat_apply, source.recurrence_inputs = context.apply, scoped_metadata
            try:
                result = original_forward(own, neighbor, False, True, h, 'none')
                require(context.calls == 1 and context.report is not None, 'Query adapter was not exercised')
                context.arrays['metadata'] = meta
                self.last_report = {**context.report, 'state': self.last_state_report}
                self.last_arrays = context.arrays
                return result
            finally:
                host._keat_apply, source.recurrence_inputs = original_hook, original_metadata

        def forward(self, own, neighbor, probability, horizon_values=HORIZONS):
            return self.forward_batch(own, neighbor, probability, horizon_values)

        model.forward_batch = MethodType(forward_batch, model)
        model.forward = MethodType(forward, model)
    else:
        torch, *_ = source._runtime()
        torch.manual_seed(int(seed))
        if str(device).startswith('cuda'):
            torch.cuda.manual_seed_all(int(seed))

        class ContextPredictor(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.dc1_arm = arm
                if arm == 'mlp':
                    self.network = torch.nn.Sequential(torch.nn.Linear(42, 128), torch.nn.ReLU(),
                        torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
                else:
                    self.recurrent = torch.nn.GRU(2, 32, batch_first=True)
                    self.network = torch.nn.Sequential(torch.nn.Linear(42, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
                self.last_report = self.last_arrays = None

            def parameter_counts(self):
                return {'trainable': sum(p.numel() for p in self.parameters() if p.requires_grad),
                        'by_parameter': {n: p.numel() for n, p in self.named_parameters() if p.requires_grad}}

            def forward_batch(self, own, neighbor, probability, horizon_values=HORIZONS):
                own, neighbor = records(own, 'own'), records(neighbor, 'neighbor')
                probability, h = masses(probability, len(own)), horizons(horizon_values)
                meta, phase = metadata(own, neighbor, probability, h), query_phase(h)
                d = next(self.parameters()).device
                before = learned_weight_fingerprint(self)
                if self.dc1_arm == 'mlp':
                    encoded = torch.as_tensor(np.concatenate([own, neighbor], axis=1).astype(np.float32), device=d)
                else:
                    sequence = torch.as_tensor(np.stack([own, neighbor], axis=-1).astype(np.float32), device=d)
                    _, hidden = self.recurrent(sequence)
                    encoded = hidden[-1]
                x = torch.cat([encoded[:, None].expand(-1, len(h), -1),
                               torch.as_tensor(meta, device=d),
                               torch.as_tensor(phase, device=d)[None].expand(len(own), -1, -1)], dim=-1)
                logits = self.network(x).squeeze(-1)
                require(tuple(logits.shape) == (len(own), len(h)) and bool(torch.isfinite(logits).all()), 'Invalid context predictor output')
                require(learned_weight_fingerprint(self) == before, 'Forward changed learned weights')
                self.last_report = {'arm': self.dc1_arm, 'query_read_only': True,
                    'learned_weights_unchanged': True, 'raw_horizon_exposed': True,
                    'fitted_period_masses_exposed_in_all_decoders': True,
                    'HMM_state_posterior_exposed': False, 'direct_forecast_exposed': False,
                    'observations_after_cutoff': 0, 'state_reset_every_batch': True}
                self.last_arrays = {'own': own, 'neighbor': neighbor, 'period_mass': probability,
                                    'metadata': meta, 'query_phase': phase}
                return logits, None

            def forward(self, own, neighbor, probability, horizon_values=HORIZONS):
                return self.forward_batch(own, neighbor, probability, horizon_values)

        model = ContextPredictor().to(device)
    require(model.parameter_counts()['trainable'] == EXPECTED_PARAMETERS[arm], 'DC1 parameter count differs')
    return model


def preflight_fixture(device='cuda'):
    """Handwritten zero-update user-run checks; never called in preparation."""
    import torch
    own = np.zeros((3, 16), dtype=bool)
    neighbor = np.zeros_like(own)
    own[0, [0, 4, 8, 12]] = True
    neighbor[0, [1, 2, 5, 7, 12, 15]] = True
    neighbor[1, [0, 2, 6, 10, 14]] = True
    probability = np.asarray([[.7, .3], [.2, .8], [.5, .5]], dtype=np.float64)
    models = {arm: make_model(arm, 48123, device) for arm in ARMS}
    fingerprints = {arm: learned_weight_fingerprint(model) for arm, model in models.items()}
    require(len({fingerprints[a] for a in TGN_ARMS}) == 1, 'TGN initialization pairing differs')
    results = {}
    for arm, model in models.items():
        model.eval()
        with torch.no_grad():
            full, _ = model.forward_batch(own, neighbor, probability, HORIZONS)
            saved_full = full.detach().cpu().numpy()
            report = model.last_report
            require(np.array_equal(model.last_arrays['metadata'][:, :, 0], np.broadcast_to(np.arange(1, 9, dtype=np.float32)/8., (3, 8))),
                    'Raw horizon metadata was not restored')
            require(np.array_equal(model.last_arrays['metadata'][:, :, 1:3], np.broadcast_to(probability[:, None].astype(np.float32), (3, 8, 2))),
                    'Same fitted masses must remain visible to every neural arm')
            separate = []
            for i in range(3):
                one, _ = model.forward_batch(own[i:i+1], neighbor[i:i+1], probability[i:i+1], HORIZONS)
                separate.append(one.detach().cpu().numpy())
            split = np.concatenate(separate)
            require(np.allclose(saved_full, split, atol=2e-5, rtol=2e-5), 'Batch versus single fixture mismatch')
        require(learned_weight_fingerprint(model) == fingerprints[arm], 'Preflight forward changed learned weights')
        model.train()
        model.zero_grad(set_to_none=True)
        if arm in TGN_ARMS:
            model.capture_gradient = True
        logits, _ = model.forward_batch(own, neighbor, probability, [1, 2, 3, 4])
        (logits.square().mean()+logits.mean()).backward()
        require(all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()), 'Nonfinite fixture gradients')
        gradient_groups = {}
        if arm in TGN_ARMS:
            require(model.earliest_memory is not None and model.earliest_memory.grad is not None and
                    bool(model.earliest_memory.grad.abs().sum() > 0), 'No gradient reaches earliest snapshot')
            for name, module in [('memory_gru', model.host.memory_updater.memory_updater),
                                 ('attention', model.host.embedding_module.temporal_conv_layers),
                                 ('time_encoder', model.host.time_encoder),
                                 ('fusion', model.dc1_query_fusion)]:
                grad = sum(float(p.grad.detach().abs().sum().cpu()) for p in module.parameters() if p.grad is not None)
                require(grad > 0 and np.isfinite(grad), 'Missing fixture gradient in '+name)
                gradient_groups[name] = grad
            model.capture_gradient = False
        model.zero_grad(set_to_none=True)
        require(learned_weight_fingerprint(model) == fingerprints[arm], 'Gradient-only fixture changed learned weights')
        results[arm] = {'parameters': model.parameter_counts()['trainable'], 'batch_max_abs': float(np.max(np.abs(saved_full-split))),
                        'gradient_groups': gradient_groups, 'forward_guard': report,
                        'h_plus_4_logit_difference_diagnostic_only': float(np.max(np.abs(saved_full[:, :4]-saved_full[:, 4:])))}
    return {'passed': True, 'optimizer_steps': 0, 'study_cases_generated': 0,
            'same_TGN_initialization': True, 'initial_fingerprints': fingerprints, 'arms': results,
            'four_step_symmetry_required': False,
            'scope': 'handwritten technical fixtures; no scientific cohort or parameter updates'}
