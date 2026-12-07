"""Candidate-conditioned TGN and GraphMixer for user-run Colab stages only.

Importing this module does not import Torch, construct a model, generate a
cohort, fit parameters, load a checkpoint or run an inference. GraphMixer is a
documented synthetic adaptation of the pinned TGM implementation, not an
official benchmark reproduction. See MODEL_IMPLEMENTATION.md.
"""
from __future__ import annotations

import hashlib
import importlib
import os
from pathlib import Path
import sys
from types import MethodType
import numpy as np

from matched_encoding import (ARMS, ARCHITECTURES, CUTOFF, NEIGHBORS, TIME_DIM,
                              decoder_metadata, edge_and_node_context, masses,
                              pack, phase_bank, records, require)

ATOL = 2e-5
RTOL = 2e-5


def _host():
    root = Path(__file__).resolve().parent/'reference/inherited'
    require((root/'tgn_host.py').is_file(), 'Authenticated functional TGN host is missing')
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    source = importlib.import_module('tgn_host')
    require(Path(source.__file__).resolve() == root/'tgn_host.py',
            'Another tgn_host module was imported; use an isolated worker')
    return source


def fingerprint(model):
    digest = hashlib.sha256()
    for name, tensor in model.named_parameters():
        if not tensor.requires_grad:
            continue
        value = tensor.detach().contiguous().cpu().numpy()
        digest.update(name.encode()); digest.update(str(value.dtype).encode())
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.tobytes())
    return digest.hexdigest()


def parameter_counts(model):
    values = {name: p.numel() for name, p in model.named_parameters() if p.requires_grad}
    return {'trainable': sum(values.values()), 'by_parameter': values,
            'nontrainable': sum(p.numel() for p in model.parameters() if not p.requires_grad)}


def _configure(seed, device):
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(int(seed))
    if str(device).startswith('cuda'):
        torch.cuda.manual_seed_all(int(seed))
    return torch


def _fusion(torch, device):
    layer = torch.nn.Linear(32, 16, bias=True).to(device)
    with torch.no_grad():
        layer.weight.copy_(torch.cat((.5*torch.eye(16), .5*torch.eye(16)), dim=1).to(device))
        layer.bias.zero_()
    return layer


def _query_bank(model, packed, raw_features):
    import torch
    valid = torch.as_tensor(packed['valid'], device=raw_features.device)
    if model.encoding_arm == 'raw':
        norm = raw_features.norm(dim=-1, keepdim=True)
        require(bool(torch.isfinite(raw_features).all()), 'Nonfinite raw query time encoding')
        require(bool((norm[valid] > 1e-8).all()),
                'Raw time-vector norm is too small; stop, never silently amplify or divide by zero')
        query = 2.*raw_features/norm.clamp_min(1e-8)
        query = torch.where(valid[..., None], query, torch.zeros_like(query))
    else:
        bank = phase_bank(packed['channels'], packed['period_probability'], model.encoding_arm)
        query = torch.as_tensor(bank, device=raw_features.device)
    actual = query.norm(dim=-1)
    require(bool(torch.allclose(actual[valid], torch.full_like(actual[valid], 2.), atol=1e-6, rtol=1e-6)),
            'Valid pre-fusion query bank must have norm two')
    require(bool(torch.equal(query[~valid], torch.zeros_like(query[~valid]))), 'Padded banks must be zero')
    if getattr(model, 'capture_encoding', False):
        model.last_query_bank = query.detach().cpu().numpy().copy()
    return query


class _TGNContext:
    def __init__(self, model, own, neighbor, probability, horizons):
        self.model = model
        self.packed = pack(own, neighbor, probability, horizons)
        self.calls = 0

    def apply(self, neighbor_delta_times, neighbor_time_features, neighbor_edge_features,
              neighbor_node_ids, query_node_ids=None, query_times=None,
              neighbor_edge_ids=None, layer=0):
        import torch
        a = self.packed
        self.calls += 1
        require(self.calls == 1 and layer == 1, 'Expected exactly one layer-one query transform')
        require(np.array_equal(query_node_ids, a['query_node_ids'])
                and np.array_equal(query_times, a['query_times'])
                and np.array_equal(neighbor_node_ids, a['neighbor_node_ids']),
                'Candidate-conditioned sampler or query ordering changed')
        require(np.array_equal(np.asarray(query_times)[:, None]-np.asarray(neighbor_delta_times), a['event_times'])
                and neighbor_edge_ids is not None
                and np.array_equal(np.asarray(neighbor_edge_ids) > 0, a['valid']),
                'Event timestamps, ordering or padding changed')
        t, e = neighbor_time_features, neighbor_edge_features
        require(t.shape == (*a['valid'].shape, TIME_DIM) and t.dtype == torch.float32,
                'Unexpected TGN time-feature layout')
        query = _query_bank(self.model, a, t)
        cutoff = self.model.host.time_encoder(torch.as_tensor(a['cutoff_age'], device=t.device))
        fused = self.model.query_fusion(torch.cat((query, cutoff), dim=-1))
        valid = torch.as_tensor(a['valid'], device=t.device)
        output = torch.where(valid[..., None], fused, t)
        require(bool(torch.isfinite(output).all()), 'Nonfinite fused TGN features')
        self.model.last_encoding_report = _report(self.model, a, query)
        return output, e


def _report(model, packed, query):
    valid = packed['valid']
    norms = query.detach().norm(dim=-1).cpu().numpy()
    return {'architecture': model.architecture, 'arm': model.encoding_arm,
            'cutoff': CUTOFF, 'valid_event_slots': int(valid.sum()),
            'empty_query_rows': int((~valid.any(axis=1)).sum()),
            'maximum_pre_fusion_norm_error': float(np.max(np.abs(norms[valid]-2))) if valid.any() else 0.,
            'pre_fusion_query_norm': 2, 'post_fusion_norm_matched': False,
            'candidate_specific_encoding': True, 'node_only_cache_reused': False,
            'decoder_raw_horizon': False, 'decoder_period_masses': False,
            'hidden_clock_or_sharing_supplied': False, 'edge_features_scaled': False,
            'neighborhood_anchored_at_cutoff': True, 'historical_message_transform_changed': False}


def _make_tgn(arm, seed, device):
    source = _host()
    model = source.make_model('native', seed, device)
    import torch
    model.query_fusion = _fusion(torch, device)
    model.architecture, model.encoding_arm = 'tgn', arm
    model.last_encoding_report = None
    require(model.parameter_counts()['trainable'] == 50434, 'Inherited matched TGN parameter count changed')
    host_module = importlib.import_module('train.models.MemoryModel')
    expected = Path(source.__file__).resolve().parent/'runtime/train/models/MemoryModel.py'
    require(Path(host_module.__file__).resolve() == expected, 'Incorrect inherited attention host')
    original_hook, original_metadata = host_module._keat_apply, source.recurrence_inputs
    original_forward = model.forward_batch

    def forward_batch(self, own, neighbor, probability, horizons):
        require(host_module._keat_apply is original_hook and source.recurrence_inputs is original_metadata,
                'Overlapping model hooks; sequential isolated workers are required')
        own, neighbor = records(own, 'own'), records(neighbor, 'neighbor')
        probability = masses(probability, len(own))
        context = _TGNContext(self, own, neighbor, probability, horizons)
        def metadata(*args, **kwargs):
            value, phi = original_metadata(*args, **kwargs)
            self.last_decoder_metadata = decoder_metadata(own, horizons)
            return self.last_decoder_metadata, np.zeros_like(phi)
        host_module._keat_apply, source.recurrence_inputs = context.apply, metadata
        try:
            result = original_forward(own, neighbor, False, True, horizons, 'none')
            require(context.calls == 1, 'The query encoding transform was not exercised')
            return result
        finally:
            host_module._keat_apply, source.recurrence_inputs = original_hook, original_metadata
    model.forward_batch = MethodType(forward_batch, model)
    model.forward = MethodType(forward_batch, model)
    return model


def _make_graphmixer(arm, seed, device):
    torch = _configure(seed, device)

    class FixedTimeEncoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Linear(1, TIME_DIM)
            with torch.no_grad():
                self.w.weight.copy_(torch.from_numpy((1/10**np.linspace(0, 9, TIME_DIM)).reshape(TIME_DIM, 1)).float())
                self.w.bias.zero_()
            for p in self.parameters():
                p.requires_grad = False
        def forward(self, times):
            return torch.cos(self.w(times.unsqueeze(-1).float()))

    class Mixer(torch.nn.Module):
        """Pinned TGM residual token/channel mixer; no attention or message passing."""
        def __init__(self):
            super().__init__()
            self.token_norm = torch.nn.LayerNorm(NEIGHBORS)
            self.token_feedforward = torch.nn.Sequential(torch.nn.Linear(NEIGHBORS, 16), torch.nn.GELU(),
                                                        torch.nn.Linear(16, NEIGHBORS))
            self.channel_norm = torch.nn.LayerNorm(32)
            self.channel_feedforward = torch.nn.Sequential(torch.nn.Linear(32, 128), torch.nn.GELU(),
                                                          torch.nn.Linear(128, 32))
        def forward(self, x):
            x = x+self.token_feedforward(self.token_norm(x.transpose(1, 2))).transpose(1, 2)
            return x+self.channel_feedforward(self.channel_norm(x))

    class GraphMixer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.architecture, self.encoding_arm = 'graphmixer', arm
            self.time_encoder = FixedTimeEncoder()
            self.query_fusion = _fusion(torch, device)
            self.projection_layer = torch.nn.Linear(4+TIME_DIM, 32)
            self.mixers = torch.nn.ModuleList([Mixer(), Mixer()])
            self.output_layer = torch.nn.Linear(64, 32)
            # Same decoder dimensions and observed metadata as the TGN host.
            self.decoder = torch.nn.Sequential(torch.nn.Linear(104, 128), torch.nn.ReLU(),
                                               torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
            self.gate = torch.nn.Sequential(torch.nn.Linear(104, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
            torch.nn.init.zeros_(self.gate[-1].weight)
            torch.nn.init.zeros_(self.gate[-1].bias)
            self.last_encoding_report = self.last_state_report = self.last_decoder_metadata = None

        def parameter_counts(self):
            return parameter_counts(self)

        def forward_batch(self, own, neighbor, probability, horizons):
            own, neighbor = records(own, 'own'), records(neighbor, 'neighbor')
            a = pack(own, neighbor, probability, horizons)
            dev = next(self.parameters()).device
            valid = torch.as_tensor(a['valid'], device=dev)
            lag = torch.as_tensor(a['query_times'][:, None]-a['event_times'], device=dev, dtype=torch.float32)
            raw = self.time_encoder(lag)
            query = _query_bank(self, a, raw)
            cutoff = self.time_encoder(torch.as_tensor(a['cutoff_age'], device=dev))
            time = self.query_fusion(torch.cat((query, cutoff), dim=-1))
            edge, node = edge_and_node_context(a)
            edge = torch.as_tensor(edge, device=dev)
            node = torch.as_tensor(node, device=dev)
            x = self.projection_layer(torch.cat((edge, time), dim=-1))
            x = torch.where(valid[..., None], x, torch.zeros_like(x))
            for layer in self.mixers:
                x = layer(x)
                x = torch.where(valid[..., None], x, torch.zeros_like(x))
            pooled = x.sum(dim=1)/valid.sum(dim=1, keepdim=True).clamp_min(1)
            require(bool(torch.equal(pooled[~valid.any(dim=1)], torch.zeros_like(pooled[~valid.any(dim=1)]))),
                    'All-padding link representation must be exactly zero')
            embedding = self.output_layer(torch.cat((pooled, node), dim=-1))
            embedding = embedding.reshape(len(own), len(horizons), 96)
            metadata = decoder_metadata(own, horizons)
            self.last_decoder_metadata = metadata.copy()
            m = torch.as_tensor(metadata, device=dev)
            phi = torch.zeros((len(own), len(horizons), 2), device=dev)
            z = torch.cat((embedding, m, phi), dim=-1)
            logits = (self.decoder(z)+self.gate(z)).squeeze(-1)
            require(logits.shape == (len(own), len(horizons)) and bool(torch.isfinite(logits).all()),
                    'Invalid GraphMixer logit shape or values')
            self.last_encoding_report = _report(self, a, query)
            self.last_state_report = {'functional_state': False, 'query_read_only': True,
                                      'pending_messages': 0, 'cutoff': CUTOFF,
                                      'stateful_memory': False, 'node_identity_parameters': False}
            return logits, None

        def forward(self, own, neighbor, probability, horizons):
            return self.forward_batch(own, neighbor, probability, horizons)

    model = GraphMixer().to(device)
    require(parameter_counts(model)['trainable'] == 47538,
            'Matched GraphMixer parameter count changed')
    return model


def make_model(architecture, arm, seed, device):
    """Explicit user-run factory. Never invoked by author-side tests."""
    require(architecture in ARCHITECTURES and arm in ARMS, 'Unknown architecture or encoding arm')
    return (_make_tgn if architecture == 'tgn' else _make_graphmixer)(arm, seed, device)


def preflight_fixture(device):
    """User-run hand-built fixtures only: zero optimizer steps or study cohorts."""
    import io
    import torch
    own = np.zeros((3, 16), bool); neighbor = np.zeros_like(own)
    own[0, [0, 4, 8, 12]] = True
    neighbor[0, [2, 6, 10, 14]] = True
    neighbor[1, [1, 5, 9, 13]] = True
    probability = np.asarray([[.5, .5], [.25, .75], [.4, .6]])
    onehot = np.asarray([[1., 0.], [0., 1.], [1., 0.]])
    report = {'optimizer_steps': 0, 'generated_study_cases': 0, 'device': str(device),
              'absolute_tolerance': ATOL, 'relative_tolerance': RTOL, 'architectures': {}}
    for architecture in ARCHITECTURES:
        models = {arm: make_model(architecture, arm, 91421, device) for arm in ARMS}
        hashes = {arm: fingerprint(model) for arm, model in models.items()}
        counts = {arm: parameter_counts(model)['trainable'] for arm, model in models.items()}
        require(len(set(hashes.values())) == 1 and len(set(counts.values())) == 1,
                'Within-architecture parameters/initialization are not matched')
        local = {'matched_initial_parameters': True, 'initialization_hashes': hashes,
                 'trainable_counts': counts, 'arms': {}}
        onehot_logits = {}
        for arm, model in models.items():
            model.eval()
            before = fingerprint(model)
            with torch.no_grad():
                logits, _ = model.forward_batch(own, neighbor, probability, list(range(1, 9)))
                logits = logits.detach().cpu().numpy()
                rowwise = np.concatenate([model.forward_batch(own[i:i+1], neighbor[i:i+1],
                                             probability[i:i+1], list(range(1, 9)))[0].cpu().numpy()
                                          for i in range(len(own))], axis=0)
                require(np.allclose(logits, rowwise, atol=ATOL, rtol=RTOL), 'Batching changed prediction beyond tolerance')
                cycle = float(np.max(np.abs(logits[:, :4]-logits[:, 4:])))
                if arm != 'raw':
                    require(np.allclose(logits[:, :4], logits[:, 4:], atol=ATOL, rtol=RTOL),
                            'Four-step representation symmetry was violated')
                onehot_logits[arm] = model.forward_batch(own, neighbor, onehot, [1, 2, 3, 4])[0].cpu().numpy()
                # Distinct candidate-conditioned representations are checked on identical records.
                duplicated = np.repeat(own[:1], 2, axis=0)
                duplicated_neighbor = np.repeat(neighbor[:1], 2, axis=0)
                model.capture_encoding = True
                model.forward_batch(duplicated, duplicated_neighbor, np.asarray([[1., 0.], [0., 1.]]), [1, 2])
                require(model.last_encoding_report['candidate_specific_encoding'], 'Candidate identity was not preserved')
                banks = model.last_query_bank.reshape(2, 2, 3, NEIGHBORS, TIME_DIM)
                if arm in ('hard', 'fitted_soft'):
                    require(not np.array_equal(banks[0], banks[1]), 'Distinct candidate clocks collapsed to a node-only bank')
                else:
                    require(np.array_equal(banks[0], banks[1]), 'Raw/equal controls unexpectedly use fitted weights')
                model.capture_encoding = False
                model.last_query_bank = None
                buffer = io.BytesIO()
                torch.save(model.state_dict(), buffer); buffer.seek(0)
                restored = make_model(architecture, arm, 3412, device)
                restored.load_state_dict(torch.load(buffer, map_location=device, weights_only=True))
                restored.eval()
                after = restored.forward_batch(own, neighbor, probability, list(range(1, 9)))[0].cpu().numpy()
                require(np.allclose(logits, after, atol=ATOL, rtol=RTOL), 'Checkpoint roundtrip changed predictions')
                require(np.all(model.last_decoder_metadata[:, :, :2] == 0), 'Raw horizon or hidden sharing reached decoder')
            require(fingerprint(model) == before, 'Read-only fixture modified learned parameters')
            local['arms'][arm] = {'batching_passed': True, 'checkpoint_roundtrip_passed': True,
                                 'four_step_logit_max_difference': cycle,
                                 'periodic_symmetry_required': arm != 'raw',
                                 'encoding_report': model.last_encoding_report}
        require(np.allclose(onehot_logits['hard'], onehot_logits['fitted_soft'], atol=ATOL, rtol=RTOL),
                'One-hot fitted-soft must equal hard under identical parameters')
        # Full-pipeline gradients, but no label fitting and no optimizer exists.
        probe = models['fitted_soft']
        probe.train(); probe.zero_grad(set_to_none=True)
        if architecture == 'tgn':
            probe.capture_gradient = True
        values, _ = probe.forward_batch(own, neighbor, probability, [1, 2, 3, 4])
        (values.square().mean()+values.mean()).backward()
        grads = [p.grad for p in probe.parameters() if p.requires_grad and p.grad is not None]
        require(grads and all(bool(torch.isfinite(g).all()) for g in grads)
                and sum(float(g.abs().sum()) for g in grads) > 0, 'Missing/nonfinite gradient probe')
        require(probe.query_fusion.weight.grad is not None and bool(probe.query_fusion.weight.grad.abs().sum() > 0),
                'No gradient reached query fusion')
        if architecture == 'tgn':
            require(probe.earliest_memory is not None and probe.earliest_memory.grad is not None
                    and bool(probe.earliest_memory.grad.abs().sum() > 0), 'No gradient reached earliest functional memory')
            probe.capture_gradient = False
        else:
            require(probe.mixers[0].token_feedforward[0].weight.grad is not None
                    and bool(probe.mixers[0].token_feedforward[0].weight.grad.abs().sum() > 0),
                    'No gradient reached GraphMixer token mixing')
            require(all(not p.requires_grad for p in probe.time_encoder.parameters()), 'GraphMixer time encoder must remain fixed')
        probe.zero_grad(set_to_none=True)
        require(fingerprint(probe) == hashes['fitted_soft'], 'Gradient-only fixture changed parameters')
        local['onehot_equivalence_passed'] = local['gradient_probe_passed'] = True
        report['architectures'][architecture] = local
    return report
