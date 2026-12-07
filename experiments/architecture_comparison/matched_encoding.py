"""Observed-only matched encoding contracts; no scientific work on import.

The phase/packing functions reuse the authenticated released synthetic host.
NumPy-only tests use hand-written records, never generated study populations.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import numpy as np

ARMS = ('raw', 'hard', 'equal', 'fitted_soft')
ARCHITECTURES = ('tgn', 'graphmixer')
TIME_DIM, NEIGHBORS, CUTOFF = 16, 32, 95
MASS_ROUNDOFF_TOLERANCE = 1e-12


def require(condition, message):
    if not bool(condition):
        raise RuntimeError(message)


def _reference():
    path = Path(__file__).resolve().parent/'reference/clock_weights_encoding.py'
    require(path.is_file(), 'Authenticated reference encoding is missing')
    spec = importlib.util.spec_from_file_location('matched_reference_encoding', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records(value, label):
    a = np.asarray(value)
    require(a.dtype.kind == 'b' and a.ndim == 2 and a.shape[1] == 16 and len(a) > 0,
            f'{label} must be a nonempty Boolean Bx16 record matrix')
    return a.copy()


def masses(value, rows=None):
    """Correct only float64 roundoff, never a scientifically invalid posterior."""
    a = np.asarray(value, dtype=np.float64)
    require(a.ndim == 2 and a.shape[1] == 2 and (rows is None or len(a) == rows),
            'Expected Bx2 period masses')
    tol = MASS_ROUNDOFF_TOLERANCE
    require(np.isfinite(a).all() and np.all(a >= -tol) and np.all(a <= 1+tol)
            and np.allclose(a.sum(axis=1), 1, atol=tol, rtol=0),
            'Invalid fitted period probabilities; no broad clipping is permitted')
    a = np.clip(a, 0., 1.)
    return a/a.sum(axis=1, keepdims=True)


def weights(value, arm):
    require(arm in ARMS and arm != 'raw', 'A phase-weight arm is required')
    p = masses(value)
    if arm == 'hard':
        out = np.zeros_like(p)
        out[np.arange(len(p)), np.argmax(p, axis=1)] = 1.
        return out
    if arm == 'equal':
        return np.full_like(p, 1/np.sqrt(2))
    return p/np.linalg.norm(p, axis=1, keepdims=True)


def phase_bank(channels, probability, arm):
    c = np.asarray(channels)
    require(c.ndim == 3 and c.shape[-1] == 4 and c.dtype == np.float32
            and np.isfinite(c).all(), 'Expected finite float32 Qx32x4 phase channels')
    w = weights(masses(probability, len(c)), arm)
    bank = (c.astype(np.float64)*np.repeat(w, 2, axis=1)[:, None, :]).astype(np.float32)
    return np.tile(bank, (1, 1, 4))


def pack(own, neighbor, probability, horizons):
    own, neighbor = records(own, 'own'), records(neighbor, 'neighbor')
    require(own.shape == neighbor.shape, 'Own and neighbor shapes differ')
    return _reference().encoding_records(own, neighbor, masses(probability, len(own)), horizons)


def decoder_metadata(own, horizons):
    """Same six observed-only metadata slots as the retained TGN comparison.

    Horizon and hidden-sharing slots are zero, visibility is constant one.
    Counts, fixed-cutoff last-event age and median-estimate availability remain.
    The raw median period and engineered phase cue are not decoder inputs.
    """
    own = records(own, 'own')
    h = np.asarray(horizons)
    require(h.ndim == 1 and len(h) and h.dtype.kind in 'iu'
            and len(np.unique(h)) == len(h) and np.all((h >= 1) & (h <= 8)),
            'Unique horizons 1 through 8 are required')
    m = np.zeros((len(own), len(h), 6), np.float32)
    m[:, :, 2] = 1.
    m[:, :, 3] = own.sum(axis=1)[:, None]/16.
    for i, row in enumerate(own):
        present = np.flatnonzero(row)
        m[i, :, 4] = (15-present[-1])/16. if len(present) else 1.
        m[i, :, 5] = float(len(present) >= 3)
    return m


def edge_and_node_context(packed):
    """GraphMixer link attributes and cutoff-fixed event-weighted node context.

    Static features identify the three visible motif roles, not motif identity
    or hidden clock. Repeated event neighbors count repeatedly, matching the
    occurrence-list mean in the pinned GraphMixer node-context branch.
    """
    valid = packed['valid']
    edge = np.zeros(valid.shape+(4,), np.float32)
    for stream in (0, 1):
        edge[..., stream] = valid & (packed['event_stream'] == stream)
    node = np.zeros((len(valid), 32), np.float32)
    node[np.arange(len(valid)), packed['node_role']] = 1.
    for row in range(len(valid)):
        ids = packed['neighbor_node_ids'][row, valid[row]]
        if len(ids):
            for role in range(3):
                node[row, role] += np.mean((ids-1) % 3 == role)
    return edge, node
