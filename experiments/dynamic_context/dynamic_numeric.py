"""Narrow float64 simplex repair for the DC1 v1.0.1 period-mass interface.

This module performs no inference, fitting, generation, or model execution.
It never mutates its input. It repairs only a bounded summation-roundoff
neighborhood of the two-component probability simplex, preserving support.
"""
from __future__ import annotations

import numpy as np


PERIOD_MASS_EPSILON = float(np.finfo(np.float64).eps)
PERIOD_MASS_TOLERANCE = 8 * PERIOD_MASS_EPSILON


def _require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def canonical_period_masses(value, count=None, *, return_report=False):
    """Validate and canonicalize nonempty N x 2 float64 period probabilities.

    Every input must be finite and nonnegative. Endpoint excess above one and
    absolute row-sum error must both be at most eight float64 epsilons. Larger
    errors are rejected, never clipped or normalized away. Divide by each row
    sum, then close its larger component as one minus its smaller component.
    The latter one-rounding closure makes this two-component representation
    exactly normalized and idempotent without dropping any positive support.
    Exact zeros stay zero; no floor, pseudocount, or support expansion is used.

    ``return_report=True`` returns (canonical_array, JSON-serializable_report).
    Otherwise only the new array is returned. Both forms leave input intact.
    """
    try:
        original = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('Period masses must be convertible to float64') from exc
    _require(original.ndim == 2 and original.shape[1] == 2 and len(original) > 0,
             'Period masses must be a nonempty N x 2 array')
    if count is not None:
        _require(isinstance(count, (int, np.integer)) and count > 0
                 and original.shape == (int(count), 2),
                 'Period mass row count does not match the observed histories')
    _require(np.isfinite(original).all(), 'Period masses contain nonfinite values')
    _require(np.all(original >= 0), 'Negative period mass is not rounding-repaired')
    maximum = float(original.max())
    _require(maximum <= 1 + PERIOD_MASS_TOLERANCE,
             'Period mass endpoint excess exceeds eight float64 epsilons')
    row_sum = original.sum(axis=1)
    _require(np.isfinite(row_sum).all() and np.all(row_sum > 0),
             'Period mass row sums must be finite and positive')
    row_error = np.abs(row_sum - 1.)
    _require(np.all(row_error <= PERIOD_MASS_TOLERANCE),
             'Period mass normalization error exceeds eight float64 epsilons')

    canonical = original / row_sum[:, None]
    # Keep the smaller coordinate, including arbitrarily small positive mass.
    # Correcting the larger coordinate avoids erasing a tiny positive tail.
    larger = np.argmax(canonical, axis=1)
    rows = np.arange(len(canonical))
    canonical[rows, larger] = 1. - canonical[rows, 1-larger]
    _require(np.isfinite(canonical).all() and np.all((canonical >= 0) & (canonical <= 1)),
             'Canonical period masses are not finite probabilities')
    _require(np.array_equal(canonical.sum(axis=1), np.ones(len(canonical))),
             'Canonical period masses failed exact normalization')
    _require(np.array_equal(original == 0, canonical == 0)
             and np.array_equal(original > 0, canonical > 0),
             'Period mass normalization changed exact zero or positive support')
    difference = np.abs(canonical - original)
    _require(float(difference.max()) <= 2 * PERIOD_MASS_TOLERANCE,
             'Period mass normalization changed values beyond its bounded repair')
    if not return_report:
        return canonical
    report = {
        'dtype': 'float64', 'shape': list(original.shape),
        'epsilon': PERIOD_MASS_EPSILON, 'tolerance': PERIOD_MASS_TOLERANCE,
        'input_minimum': float(original.min()), 'input_maximum': maximum,
        'input_above_one_count': int(np.sum(original > 1)),
        'input_maximum_endpoint_excess': max(0., maximum - 1.),
        'input_maximum_row_sum_error': float(row_error.max()),
        'changed_rows': int(np.sum(np.any(canonical != original, axis=1))),
        'changed_entries': int(np.sum(canonical != original)),
        'maximum_absolute_change': float(difference.max()),
        'output_exact_row_normalization': True,
        'zero_support_preserved': True, 'positive_support_preserved': True,
        'input_mutated': False,
        'operation': 'divide_by_row_sum_then_close_larger_component_from_smaller',
        'clipping_floor_or_pseudocount': False,
    }
    return canonical, report
