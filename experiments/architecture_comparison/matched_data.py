"""Fresh paired synthetic data. Scientific entry points run only in Colab.

No cohorts, fits, predictions, or models are created by importing this module.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
import numpy as np

ARMS = ('raw', 'hard', 'equal', 'fitted_soft')
ARCHITECTURES = ('tgn', 'graphmixer')
BLOCKS = tuple(f'B{i:02d}' for i in range(16))
TUNING_BLOCKS = ('D00', 'D01')
CLOCKS = np.asarray([(2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)], np.int64)
TIMES = np.arange(80, 96, dtype=np.int64)
TRUE_THETA = np.asarray([.5, 1/3, 1/3, .875, .1875, .875, .75, .5], np.float64)


def require(value, message):
    if not bool(value):
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def clock_module():
    path = Path(__file__).parent / 'reference' / 'clock_inference.py'
    require(path.is_file(), 'Missing authenticated clock-inference source')
    name = '_matched_reference_clock'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def validate_block(block):
    require(block in BLOCKS + TUNING_BLOCKS, 'Undeclared paired block: ' + str(block))


def parse_fit(fit):
    fields = fit.split('__')
    require(len(fields) in (3, 4), 'Invalid fit identifier')
    block, architecture, arm = fields[:3]
    validate_block(block)
    require(architecture in ARCHITECTURES and arm in ARMS, 'Invalid model/arm')
    if block in TUNING_BLOCKS:
        require(len(fields) == 4 and fields[3] in ('lr0', 'lr1', 'lr2'), 'Tuning fit needs lr0/lr1/lr2')
    else:
        require(len(fields) == 3, 'Main fit must not select a per-arm learning rate')
    return block, architecture, arm, int(fields[3][2:]) if len(fields) == 4 else None


def seed(spec, block, split, component):
    validate_block(block)
    key = [spec['namespace'], int(spec['base_seed']), block, split, component]
    return int.from_bytes(hashlib.sha256(json.dumps(key, separators=(',', ':')).encode()).digest()[:16], 'big')


def model_seed(spec, block, architecture):
    require(architecture in ARCHITECTURES, 'Unknown architecture')
    return seed(spec, block, 'model', architecture) % (2**31 - 1)


def normalized_masses(masses):
    """Only bounded floating-point roundoff is projected; no probability floor."""
    value = np.asarray(masses, np.float64)
    require(value.ndim == 2 and value.shape[1] == 2 and np.isfinite(value).all(), 'Invalid fitted mass layout')
    require(np.all(value >= -1e-12) and np.all(value <= 1 + 1e-12) and
            np.allclose(value.sum(1), 1., atol=1e-12, rtol=0), 'Substantive fitted-mass violation')
    result = np.clip(value, 0., 1.)
    result /= result.sum(1, keepdims=True)
    return result


def labels_for_clock(clock_index, horizons):
    index = np.asarray(clock_index)
    h = np.asarray(horizons)
    require(index.ndim == 1 and index.dtype.kind in 'iu' and np.all((index >= 0) & (index < 6)), 'Invalid clock')
    require(h.ndim == 1 and h.dtype.kind in 'iu' and np.all((h >= 1) & (h <= 8)), 'Invalid horizons')
    period, phase = CLOCKS[index].T
    return ((95 + h[None, :]) % period[:, None] == phase[:, None]).astype(np.float32)


def generate(spec, block, split, count):
    """Explicit scientific generation; never invoked by author-side validation."""
    validate_block(block)
    expected = dict(calibration=7680, train=2048, validation=512, test=4096)
    require(split in expected and count == expected[split], 'Undeclared sample size')
    require(split != 'test' or block in BLOCKS, 'Tuning test data are forbidden')
    def rng(component):
        return np.random.default_rng(seed(spec, block, split, component))
    prior = np.asarray([.25, .25, .125, .125, .125, .125])
    own_clock = np.searchsorted(prior.cumsum(), rng('own_clock').random(count), side='right')
    independent_clock = np.searchsorted(prior.cumsum(), rng('independent_clock').random(count), side='right')
    shared = rng('sharing').random(count) < .5
    neighbor_clock = np.where(shared, own_clock, independent_clock)
    law = rng('law').integers(0, 3, count)
    parity = rng('parity').integers(0, 2, count)
    p, phase = CLOCKS[own_clock].T
    pn, phase_n = CLOCKS[neighbor_clock].T
    own_opportunities = TIMES[None, :] % p[:, None] == phase[:, None]
    neighbor_opportunities = TIMES[None, :] % pn[:, None] == phase_n[:, None]
    opportunity_index = own_opportunities.cumsum(1) - 1
    eligible = own_opportunities & ((law[:, None] != 2) | (opportunity_index % 2 == parity[:, None]))
    rates = np.asarray([.875, .1875, .875])[law]
    own = eligible & (rng('own_recording').random((count, 16)) < rates[:, None])
    neighbor = neighbor_opportunities & (rng('neighbor_recording').random((count, 16)) < .75)
    return dict(own=own, neighbor=neighbor, pair_index=np.arange(count, dtype=np.int64),
                clock_index=own_clock.astype(np.int64), neighbor_clock_index=neighbor_clock.astype(np.int64),
                shared_indicator=shared, law=law, parity=parity)


def schedule(spec, block, epoch):
    require(1 <= epoch <= 32, 'Undeclared epoch')
    order = np.random.default_rng(seed(spec, block, 'schedule', str(epoch))).permutation(2048)
    return [order[start:start + 64] for start in range(0, 2048, 64)]


def schedule_hash(batches):
    h = hashlib.sha256()
    for batch in batches:
        h.update(np.asarray(batch, dtype='<i8').tobytes())
    return h.hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def fitted_predictions(own, neighbor, theta):
    result = clock_module().predict(own, neighbor, theta)
    audit = {}
    for key in ('context_period_masses', 'own_period_masses'):
        original = result[key]
        repaired = normalized_masses(original)
        audit[key] = dict(bound=1e-12, entries_below_zero=int((original < 0).sum()),
                          entries_above_one=int((original > 1).sum()),
                          maximum_row_sum_error=float(np.max(np.abs(original.sum(1)-1))),
                          maximum_absolute_change=float(np.max(np.abs(repaired-original))),
                          zero_support_preserved=bool(np.array_equal(original == 0, repaired == 0)))
        result[key] = repaired
    result['_mass_roundoff_audit'] = audit
    return result


def calibrate(output, block, spec):
    started = time.monotonic()
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    data = generate(spec, block, 'calibration', 7680)
    np.savez_compressed(output / 'CALIBRATION.npz', own=data['own'], neighbor=data['neighbor'], pair_index=data['pair_index'])
    generation_seconds = time.monotonic()-started
    settings = read_json(Path(__file__).parent / 'inputs' / 'clock_fitting_spec.json')['optimizer']
    fit_started = time.monotonic()
    result = clock_module().fit_counts(data['own'], data['neighbor'], settings)
    fit_seconds = time.monotonic()-fit_started
    result.update(block=block, calibration_pairs=7680, calibration_sha256=sha(output / 'CALIBRATION.npz'),
                  optimizer_sha256=canonical_hash(settings))
    write_json(output / 'FIT.json', result)
    write_json(output / 'REPORT.json', dict(phase='calibrate', block=block, selected_qualified=result['selected_qualified'],
               selected_nll_mean=result['selected_nll_mean'], selected_residual=result['selected_residual'],
               fit_sha256=sha(output / 'FIT.json'), future_labels_generated=False, hidden_truth_supplied=False,
               cpu_wall_seconds=time.monotonic()-started, generation_and_save_seconds=generation_seconds,
               calibration_fit_seconds=fit_seconds))


def assets(output, calibration_dir, block, spec):
    started = time.monotonic()
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    record = read_json(Path(calibration_dir) / 'FIT.json')
    require(record['block'] == block, 'Calibration block mismatch')
    theta = record['selected_theta']; clock_module().validate_theta(theta)
    counts, mass_audit = {}, {}
    for split, count, filename in [('train', 2048, 'TRAIN.npz'), ('validation', 512, 'VALIDATION.npz')]:
        data = generate(spec, block, split, count)
        prediction = fitted_predictions(data['own'], data['neighbor'], theta)
        mass_audit[split] = prediction['_mass_roundoff_audit']
        np.savez_compressed(output / filename, own=data['own'], neighbor=data['neighbor'],
                            masses=prediction['context_period_masses'], pair_index=data['pair_index'],
                            labels=labels_for_clock(data['clock_index'], [1, 2, 3, 4]))
        counts[split] = dict(pairs=count, own_zero=int((~data['own'].any(1)).sum()),
                             both_empty=int((~data['own'].any(1) & ~data['neighbor'].any(1)).sum()))
    write_json(output / 'REPORT.json', dict(phase='assets', block=block, counts=counts,
               calibration_sha256=sha(Path(calibration_dir) / 'FIT.json'),
               train_sha256=sha(output / 'TRAIN.npz'), validation_sha256=sha(output / 'VALIDATION.npz'),
               horizons=[1, 2, 3, 4], latent_fields_saved=False, test_generated=False,
               cpu_wall_seconds=time.monotonic()-started, mass_roundoff_audit=mass_audit))


def test_assets(output, calibration_dir, block, spec):
    """Lifecycle must enforce the all-128-main-fits barrier before this call."""
    require(block in BLOCKS, 'Only main blocks have evaluation cohorts')
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    record = read_json(Path(calibration_dir) / 'FIT.json')
    require(record['block'] == block, 'Calibration block mismatch')
    data = generate(spec, block, 'test', 4096)
    fitted = fitted_predictions(data['own'], data['neighbor'], record['selected_theta'])
    oracle = fitted_predictions(data['own'], data['neighbor'], TRUE_THETA)
    fields = dict(own=data['own'], neighbor=data['neighbor'], pair_index=data['pair_index'],
                  labels=labels_for_clock(data['clock_index'], range(1, 9)), masses=fitted['context_period_masses'],
                  clock_index=data['clock_index'], shared_indicator=data['shared_indicator'],
                  posterior_context=fitted['posterior_context'], entropy=fitted['context_entropy'])
    for method in ('own_hard', 'own_soft', 'context_hard', 'context_soft'):
        fields['direct_' + method] = fitted[method]
    fields['direct_known_law_context_soft'] = oracle['context_soft']
    np.savez_compressed(output / 'TEST.npz', **fields)
    write_json(output / 'REPORT.json', dict(phase='test', block=block, pairs=4096,
               calibration_sha256=sha(Path(calibration_dir) / 'FIT.json'), test_sha256=sha(output / 'TEST.npz'),
               true_clock_fields='diagnostics only; never passed to neural or fitted forecasting',
               neural_input_fields=['own', 'neighbor', 'masses'], mass_roundoff_audit=fitted['_mass_roundoff_audit']))
