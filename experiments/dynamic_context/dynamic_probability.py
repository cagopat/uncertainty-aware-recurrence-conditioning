"""DC1 finite-state forecasts and simple fitted baselines.

Import is side-effect free. Generation and fitting functions are user-run Colab
entry points; authoring checks must never call them. No original experiment
files are read or changed by this module.
"""
from __future__ import annotations

import copy
import numpy as np
from dynamic_numeric import canonical_period_masses

CLOCKS = np.asarray(((2, 0), (2, 1), (4, 0), (4, 1), (4, 2), (4, 3)), dtype=np.int64)
TIMES = np.arange(80, 96, dtype=np.int64)
FUTURE = np.arange(96, 104, dtype=np.int64)
HORIZONS = np.arange(1, 9, dtype=np.int64)
EM_MAX_ITERATIONS = 200
EM_NLL_TOLERANCE = 1e-9
EM_PARAMETER_TOLERANCE = 1e-7
EM_MONOTONIC_TOLERANCE = 1e-9
HMM_STARTS = (
    {'p2': .3, 'kappa': .65, 'a': [.1, .6], 'b': [.3, .7]},
    {'p2': .5, 'kappa': .8, 'a': [.3, .9], 'b': [.1, .6]},
    {'p2': .7, 'kappa': .95, 'a': [.15, .85], 'b': [.2, .9]},
    {'p2': .5, 'kappa': .9, 'a': [.4, .6], 'b': [.4, .6]},
)
CLOCK_STARTS = ({'p2': .3, 'r': .3}, {'p2': .5, 'r': .5},
                {'p2': .7, 'r': .7}, {'p2': .5, 'r': .85})
LOGISTIC_L2 = 1e-3


def require(value, message):
    if not bool(value):
        raise ValueError(message)


def _records(value, name, width=16):
    value = np.asarray(value)
    require(value.dtype == np.bool_ and value.ndim == 2 and value.shape[1] == width
            and len(value) > 0, f'{name}: require nonempty Boolean Nx{width}')
    return value


def _theta(theta):
    require(set(theta) == {'p2', 'kappa', 'a', 'b'}, 'Unexpected HMM theta schema')
    result = {'p2': float(theta['p2']), 'kappa': float(theta['kappa']),
              'a': np.asarray(theta['a'], dtype=np.float64),
              'b': np.asarray(theta['b'], dtype=np.float64)}
    require(np.isfinite(result['p2']) and 0 < result['p2'] < 1, 'Invalid period prior')
    require(np.isfinite(result['kappa']) and .5 <= result['kappa'] < 1, 'Invalid persistence')
    for key in ('a', 'b'):
        require(result[key].shape == (2,) and np.isfinite(result[key]).all()
                and np.all((result[key] > 0) & (result[key] < 1)), f'Invalid {key} rates')
    return result


def _json_theta(theta):
    result = _theta(theta)
    return {key: value.tolist() if isinstance(value, np.ndarray) else value
            for key, value in result.items()}


def true_theta():
    return {'p2': .5, 'kappa': .9, 'a': [.2, .8], 'b': [.2, .8]}


def clock_prior(p2):
    p2 = float(p2)
    require(np.isfinite(p2) and 0 < p2 < 1, 'Invalid period prior')
    return np.asarray([p2 / 2, p2 / 2] + [(1-p2) / 4] * 4, dtype=np.float64)


def opportunities(times):
    times = np.asarray(times)
    require(times.ndim == 1 and times.dtype.kind in 'iu' and len(times), 'Integer times required')
    return times[:, None] % CLOCKS[None, :, 0] == CLOCKS[None, :, 1]


def generate(n, seed):
    """User-authorized generation only; includes separate audit/truth arrays.

    Events are completely monitored. Z changes event occurrence itself; there
    is no additional event-recording omission process in DC1.
    """
    require(isinstance(n, (int, np.integer)) and n > 0, 'Positive motif count required')
    require(isinstance(seed, (int, np.integer)) and seed >= 0, 'Explicit nonnegative seed required')
    rng = np.random.Generator(np.random.PCG64(int(seed)))
    theta = true_theta()
    clocks = rng.choice(6, size=int(n), p=clock_prior(theta['p2']))
    initial = rng.random((n, 2))
    transitions = rng.random((n, 23, 2))
    states = np.empty((n, 24, 2), dtype=bool)
    states[:, 0] = initial < .5
    for t in range(1, 24):
        states[:, t] = np.logical_xor(states[:, t-1], transitions[:, t-1] >= theta['kappa'])
    own_uniform = rng.random((n, 24))
    neighbor_uniform = rng.random((n, 16))
    due = opportunities(np.arange(80, 104, dtype=np.int64))[:, clocks].T
    rates_a = np.asarray(theta['a'])[states[:, :, 0].astype(np.int64)]
    events = due & (own_uniform < rates_a)
    rates_b = np.asarray(theta['b'])
    return {
        'own': events[:, :16].copy(),
        'neighbor': neighbor_uniform < rates_b[states[:, :16, 0].astype(np.int64)],
        'neighbor_independent': neighbor_uniform < rates_b[states[:, :16, 1].astype(np.int64)],
        'labels': events[:, 16:].copy(),
        'clock': clocks.astype(np.int64),
        'states': states[:, :, 0].copy(),
        'independent_states': states[:, :, 1].copy(),
        'initial_uniform': initial,
        'transition_uniform': transitions,
        'candidate_uniform': own_uniform,
        'neighbor_uniform': neighbor_uniform,
    }


def _observations(own, neighbor, labels=None):
    own, neighbor = _records(own, 'own'), _records(neighbor, 'neighbor')
    require(own.shape == neighbor.shape, 'Candidate and neighbor rows differ')
    if labels is None:
        return own, neighbor, TIMES
    labels = _records(labels, 'labels', 8)
    require(len(labels) == len(own), 'Label row count differs')
    return np.concatenate((own, labels), axis=1), neighbor, np.arange(80, 104, dtype=np.int64)


def _forward(candidate, neighbor, times, theta, use_context=True):
    """Scaled clock-state filtering; returns arrays for exact arithmetic/EM."""
    theta = _theta(theta)
    candidate = np.asarray(candidate)
    require(candidate.dtype == bool and candidate.ndim == 2 and candidate.shape[1] == len(times),
            'Candidate time array mismatch')
    neighbor = _records(neighbor, 'neighbor')
    require(len(candidate) == len(neighbor), 'Neighbor row count differs')
    n, nt = candidate.shape
    due = opportunities(times)
    # Impossible positive off-clock events have zero emission, not an epsilon.
    p = due[None, :, :, None] * theta['a'][None, None, None, :]
    emission = np.where(candidate[:, :, None, None], p, 1-p)
    emission = np.broadcast_to(emission, (n, nt, 6, 2)).copy()
    if use_context:
        nb = np.where(neighbor[:, :, None], theta['b'][None, None, :],
                      1-theta['b'][None, None, :])
        emission[:, :16] *= nb[:, :, None, :]
    k = theta['kappa']
    transition = np.asarray([[k, 1-k], [1-k, k]], dtype=np.float64)
    alpha = np.empty((n, nt, 6, 2), dtype=np.float64)
    scales = np.empty((n, nt), dtype=np.float64)
    current = np.broadcast_to(clock_prior(theta['p2'])[None, :, None] * .5, (n, 6, 2)).copy()
    for t in range(nt):
        if t:
            current = current @ transition
        current *= emission[:, t]
        scales[:, t] = current.sum(axis=(1, 2))
        require(np.isfinite(scales[:, t]).all() and np.all(scales[:, t] > 0),
                'History impossible under every declared clock, or nonfinite likelihood')
        current = current / scales[:, t, None, None]
        alpha[:, t] = current
    return {'alpha': alpha, 'scales': scales, 'emission': emission,
            'transition': transition, 'due': due,
            'log_likelihood': np.log(scales).sum(axis=1)}


def infer(own, neighbor, theta, horizons=HORIZONS, use_context=True):
    """Observed-only forecasts; no future labels are accepted at inference."""
    candidate, neighbor, times = _observations(own, neighbor)
    theta = _theta(theta)
    horizons = np.asarray(horizons)
    require(horizons.ndim == 1 and len(horizons) and horizons.dtype.kind in 'iu'
            and np.all((horizons >= 1) & (horizons <= 8))
            and len(np.unique(horizons)) == len(horizons), 'Invalid horizon list')
    f = _forward(candidate, neighbor, times, theta, use_context=use_context)
    posterior = f['alpha'][:, -1]
    probability = np.empty((len(own), len(horizons)), dtype=np.float64)
    for j, h in enumerate(horizons):
        future = posterior @ np.linalg.matrix_power(f['transition'], int(h))
        due = opportunities(np.asarray([95+int(h)], dtype=np.int64))[0]
        probability[:, j] = (future * due[None, :, None] * theta['a'][None, None, :]).sum(axis=(1, 2))
    require(np.isfinite(probability).all() and np.all((probability >= 0) & (probability <= 1)),
            'Invalid forecast probabilities')
    clock = posterior.sum(axis=2)
    period_probability = canonical_period_masses(
        np.stack((clock[:, :2].sum(axis=1), clock[:, 2:].sum(axis=1)), axis=1), len(own))
    return {'probability': probability,
            'period_probability': period_probability,
            'state_probability': posterior.sum(axis=1),
            'clock_state_posterior': posterior.copy(),
            'log_likelihood': f['log_likelihood'].copy()}


def _smooth(forward):
    alpha, emission, scales = (forward[x] for x in ('alpha', 'emission', 'scales'))
    n, nt = alpha.shape[:2]
    beta = np.ones_like(alpha)
    transition = forward['transition']
    stay, total = 0., 0.
    for t in range(nt-2, -1, -1):
        next_factor = emission[:, t+1] * beta[:, t+1]
        beta[:, t] = np.einsum('ij,ncj->nci', transition, next_factor) / scales[:, t+1, None, None]
        xi = (alpha[:, t, :, :, None] * transition[None, None] * next_factor[:, :, None, :]
              / scales[:, t+1, None, None, None])
        stay += float(xi[:, :, 0, 0].sum() + xi[:, :, 1, 1].sum())
        total += float(xi.sum())
    gamma = alpha * beta
    require(np.isfinite(gamma).all() and np.allclose(gamma.sum(axis=(2, 3)), 1., atol=2e-10, rtol=0),
            'Smoothing posterior failed normalization')
    require(abs(total-n*(nt-1)) <= 1e-7 * max(1, n*(nt-1)), 'Transition sufficient-statistic mismatch')
    return gamma, stay, total


def _pack_theta(theta):
    return np.asarray([theta['p2'], theta['kappa'], *theta['a'], *theta['b']], dtype=np.float64)


def _hmm_endpoint(candidate, neighbor, times, start, index):
    theta = _json_theta(start)
    f = _forward(candidate, neighbor, times, theta)
    nll = float(-f['log_likelihood'].mean())
    trace = [{'iteration': 0, 'mean_nll': nll, 'theta': copy.deepcopy(theta)}]
    status = 'maximum_iterations'
    for iteration in range(1, EM_MAX_ITERATIONS+1):
        gamma, stay, total = _smooth(f)
        due = f['due'][None, :, :, None]
        denominator_a = (gamma * due).sum(axis=(0, 1, 2))
        numerator_a = (gamma * due * candidate[:, :, None, None]).sum(axis=(0, 1, 2))
        denominator_b = gamma[:, :16].sum(axis=(0, 1, 2))
        numerator_b = (gamma[:, :16] * neighbor[:, :, None, None]).sum(axis=(0, 1, 2))
        require(np.all(denominator_a > 0) and np.all(denominator_b > 0) and total > 0,
                'Empty EM expected exposure')
        updated = {
            'p2': float(np.clip(gamma[:, 0, :2].sum(axis=(1, 2)).mean(), .05, .95)),
            'kappa': float(np.clip(stay/total, .5, .98)),
            'a': np.clip(numerator_a/denominator_a, .02, .98).tolist(),
            'b': np.clip(numerator_b/denominator_b, .02, .98).tolist(),
        }
        if updated['a'][0] > updated['a'][1]:
            updated['a'].reverse()
            updated['b'].reverse()
        new = _forward(candidate, neighbor, times, updated)
        new_nll = float(-new['log_likelihood'].mean())
        change = float(np.max(np.abs(_pack_theta(updated)-_pack_theta(theta))))
        improvement = nll-new_nll
        require(np.isfinite(new_nll) and improvement >= -EM_MONOTONIC_TOLERANCE,
                f'EM likelihood decreased at start {index}, iteration {iteration}: {improvement}')
        trace.append({'iteration': iteration, 'mean_nll': new_nll,
                      'improvement': improvement, 'maximum_parameter_change': change,
                      'theta': copy.deepcopy(updated)})
        theta, f, nll = updated, new, new_nll
        if improvement <= EM_NLL_TOLERANCE and change <= EM_PARAMETER_TOLERANCE:
            status = 'converged_declared_tolerances'
            break
    return {'start': index, 'initial_theta': copy.deepcopy(start), 'theta': theta,
            'mean_nll': nll, 'iterations': len(trace)-1, 'status': status, 'trace': trace}


def fit_hmm(train):
    """User-run four-start bounded EM; supervised only by permitted train labels."""
    candidate, neighbor, times = _observations(train['own'], train['neighbor'], train['labels'])
    endpoints = [_hmm_endpoint(candidate, neighbor, times, start, i)
                 for i, start in enumerate(HMM_STARTS)]
    chosen = min(endpoints, key=lambda x: (x['mean_nll'], x['start']))
    return {'selected_theta': copy.deepcopy(chosen['theta']), 'selected_start': chosen['start'],
            'endpoints': endpoints, 'objective': 'mean negative joint likelihood of 24 candidate events and 16 neighbor events',
            'selection': 'lowest final training mean NLL; tie lower start index',
            'future_neighbor_observed': False, 'validation_or_test_used': False,
            'max_iterations': EM_MAX_ITERATIONS, 'nll_tolerance': EM_NLL_TOLERANCE,
            'parameter_tolerance': EM_PARAMETER_TOLERANCE,
            'monotonic_tolerance': EM_MONOTONIC_TOLERANCE,
            'global_optimum_certified': False, 'training_motifs': len(candidate)}


def _clock_infer_events(events, times, theta):
    require(set(theta) == {'p2', 'r'}, 'Unexpected static-clock theta schema')
    r = float(theta['r'])
    require(np.isfinite(r) and 0 < r < 1, 'Invalid static opportunity occurrence rate')
    due = opportunities(times)
    compatible = np.all(~events[:, :, None] | due[None], axis=1)
    successes = events.sum(axis=1)[:, None]
    counts = due.sum(axis=0)[None]
    ll = successes*np.log(r)+(counts-successes)*np.log1p(-r)
    ll = np.where(compatible, ll, -np.inf)+np.log(clock_prior(theta['p2']))[None]
    maximum = ll.max(axis=1)
    require(np.isfinite(maximum).all(), 'Impossible static-clock history')
    mass = np.exp(ll-maximum[:, None])
    normalizer = mass.sum(axis=1)
    posterior = mass / normalizer[:, None]
    return posterior, maximum+np.log(normalizer), due


def infer_clock(own, theta, horizons=HORIZONS):
    own = _records(own, 'own')
    horizons = np.asarray(horizons)
    require(horizons.ndim == 1 and len(horizons) and horizons.dtype.kind in 'iu'
            and np.all((horizons >= 1) & (horizons <= 8))
            and len(np.unique(horizons)) == len(horizons), 'Invalid horizon list')
    posterior, log_likelihood, _ = _clock_infer_events(own, TIMES, theta)
    prediction = posterior @ opportunities(95+horizons).T * float(theta['r'])
    return {'probability': prediction,
            'period_probability': np.stack((posterior[:, :2].sum(axis=1), posterior[:, 2:].sum(axis=1)), axis=1),
            'clock_probability': posterior, 'log_likelihood': log_likelihood}


def fit_clock(train):
    """User-run static-clock EM; no neighbor or latent truth is consumed."""
    events, _, times = _observations(train['own'], train['neighbor'], train['labels'])
    endpoints = []
    for index, initial in enumerate(CLOCK_STARTS):
        theta = dict(initial)
        posterior, log_likelihood, due = _clock_infer_events(events, times, theta)
        nll = float(-log_likelihood.mean())
        trace = [{'iteration': 0, 'mean_nll': nll, 'theta': dict(theta)}]
        status = 'maximum_iterations'
        for iteration in range(1, EM_MAX_ITERATIONS+1):
            exposure = float((posterior * due.sum(axis=0)[None]).sum())
            require(exposure > 0, 'No static-clock exposure')
            updated = {'p2': float(np.clip(posterior[:, :2].sum(axis=1).mean(), .05, .95)),
                       'r': float(np.clip(events.sum()/exposure, .02, .98))}
            new_posterior, log_likelihood, _ = _clock_infer_events(events, times, updated)
            new_nll = float(-log_likelihood.mean())
            change = max(abs(updated[key]-theta[key]) for key in theta)
            improvement = nll-new_nll
            require(np.isfinite(new_nll) and improvement >= -EM_MONOTONIC_TOLERANCE,
                    'Static-clock EM likelihood decreased')
            trace.append({'iteration': iteration, 'mean_nll': new_nll,
                          'improvement': improvement, 'maximum_parameter_change': change,
                          'theta': dict(updated)})
            theta, posterior, nll = updated, new_posterior, new_nll
            if improvement <= EM_NLL_TOLERANCE and change <= EM_PARAMETER_TOLERANCE:
                status = 'converged_declared_tolerances'
                break
        endpoints.append({'start': index, 'initial_theta': dict(initial), 'theta': theta,
                          'mean_nll': nll, 'iterations': len(trace)-1, 'status': status, 'trace': trace})
    chosen = min(endpoints, key=lambda x: (x['mean_nll'], x['start']))
    return {'selected_theta': dict(chosen['theta']), 'selected_start': chosen['start'],
            'endpoints': endpoints, 'objective': 'mean negative candidate-only 24-event likelihood under static opportunity occurrence rate',
            'selection': 'lowest final training mean NLL; tie lower start index',
            'validation_or_test_used': False, 'neighbor_used': False,
            'global_optimum_certified': False, 'training_motifs': len(events)}


def _masses(value, n):
    return canonical_period_masses(value, n)


def logistic_features(own, neighbor, masses, horizons=HORIZONS):
    """Complete observed-history bits plus fixed inexpensive context summaries.

    Returns motif-major/horizon-minor matrix and stable feature-name list.
    No fitted direct event probability or HMM state posterior is a feature.
    """
    own, neighbor = _records(own, 'own'), _records(neighbor, 'neighbor')
    require(own.shape == neighbor.shape, 'Record rows differ')
    masses = _masses(masses, len(own))
    horizons = np.asarray(horizons)
    require(horizons.ndim == 1 and horizons.dtype.kind in 'iu' and len(horizons)
            and np.all((horizons >= 1) & (horizons <= 8)), 'Invalid feature horizons')
    n, nh = len(own), len(horizons)
    columns, names = [], []
    def add(name, values):
        values = np.asarray(values, dtype=np.float64)
        if values.shape == (n,): values = np.broadcast_to(values[:, None], (n, nh))
        elif values.shape == (nh,): values = np.broadcast_to(values[None], (n, nh))
        require(values.shape == (n, nh) and np.isfinite(values).all(), 'Feature shape/nonfinite issue: '+name)
        names.append(name); columns.append(values.reshape(-1))
    for label, stream in [('own', own), ('neighbor', neighbor)]:
        for t in range(16): add(f'{label}_record_{80+t}', stream[:, t])
        for window in (1, 2, 4, 8, 16): add(f'{label}_mean_last_{window}', stream[:, -window:].mean(axis=1))
        last = np.max(np.where(stream, np.arange(16)[None], -1), axis=1)
        add(f'{label}_last_age_over16', np.where(last >= 0, 15-last, 16)/16.)
        add(f'{label}_empty', ~stream.any(axis=1))
    for lag in (0, 1, 2, 4):
        if lag == 0: add('coactivity_lag_0', (own & neighbor).mean(axis=1))
        else:
            add(f'neighbor_precedes_own_lag_{lag}', (own[:, lag:] & neighbor[:, :-lag]).mean(axis=1))
            add(f'own_precedes_neighbor_lag_{lag}', (own[:, :-lag] & neighbor[:, lag:]).mean(axis=1))
    add('fitted_mass_P2', masses[:, 0]); add('fitted_mass_P4', masses[:, 1])
    h = horizons.astype(np.float64)/8.
    add('horizon_over8', np.broadcast_to(h[None], (n, nh)))
    phases = []
    for period in (2, 4):
        angle = 2*np.pi*np.remainder(95+horizons, period)/period
        for trigname, value in [('cos', np.cos(angle)), ('sin', np.sin(angle))]:
            pname = f'query_{trigname}_P{period}'
            add(pname, np.broadcast_to(value[None], (n, nh)))
            phases.append((pname, value))
    for label, stream in [('own', own), ('neighbor', neighbor)]:
        for window in (4, 16):
            frequency = stream[:, -window:].mean(axis=1)
            for pname, phase in phases:
                add(f'{label}_mean_last_{window}_times_{pname}', frequency[:, None]*phase[None])
    for window in (1, 2, 4, 8):
        add(f'neighbor_mean_last_{window}_times_horizon', neighbor[:, -window:].mean(axis=1)[:, None]*h[None])
    features = np.stack(columns, axis=1)
    require(len(names) == len(set(names)), 'Duplicate feature names')
    return features, names


def sigmoid(logits):
    logits = np.asarray(logits, dtype=np.float64)
    exp_negative_absolute = np.exp(-np.abs(logits))
    return np.where(logits >= 0, 1/(1+exp_negative_absolute), exp_negative_absolute/(1+exp_negative_absolute))


def logistic_objective(parameters, design, labels, penalty=LOGISTIC_L2):
    """Stable analytic objective/gradient; final coordinate is unpenalized bias."""
    parameters, design, labels = map(lambda x: np.asarray(x, dtype=np.float64), (parameters, design, labels))
    require(design.ndim == 2 and parameters.shape == (design.shape[1]+1,)
            and labels.shape == (len(design),) and np.isfinite(design).all()
            and np.isfinite(parameters).all() and np.all((labels == 0) | (labels == 1)),
            'Invalid logistic objective inputs')
    weights, intercept = parameters[:-1], parameters[-1]
    logits = design @ weights + intercept
    loss = np.logaddexp(0., logits)-labels*logits
    value = float(loss.mean()+.5*penalty*np.dot(weights, weights))
    residual = (sigmoid(logits)-labels)/len(labels)
    gradient = np.concatenate((design.T @ residual+penalty*weights, [residual.sum()]))
    require(np.isfinite(value) and np.isfinite(gradient).all(), 'Nonfinite logistic objective')
    return value, gradient


def fit_logistic(train, masses):
    """User-run fixed-lambda fit with training-only feature standardization."""
    from scipy.optimize import minimize
    labels = _records(train['labels'], 'labels', 8)
    design, names = logistic_features(train['own'], train['neighbor'], masses)
    require(len(design) == labels.size, 'Training labels/features differ')
    mean, scale = design.mean(axis=0), design.std(axis=0)
    scale = np.where(scale >= 1e-12, scale, 1.)
    standardized = (design-mean)/scale
    y = labels.reshape(-1).astype(np.float64)
    trace = []
    def objective(x): return logistic_objective(x, standardized, y)
    def callback(x):
        value, gradient = objective(x)
        trace.append({'iteration': len(trace)+1, 'penalized_mean_bce': value,
                      'maximum_absolute_gradient': float(np.max(np.abs(gradient)))})
    result = minimize(objective, np.zeros(design.shape[1]+1), method='L-BFGS-B', jac=True,
                      callback=callback,
                      options={'maxiter': 1000, 'maxls': 50, 'ftol': 1e-12, 'gtol': 1e-7})
    value, gradient = objective(result.x)
    logits = standardized @ result.x[:-1]+result.x[-1]
    return {'coefficients': result.x[:-1].tolist(), 'intercept': float(result.x[-1]),
            'mean': mean.tolist(), 'scale': scale.tolist(), 'feature_names': names,
            'l2': LOGISTIC_L2, 'penalty_scope': 'sum squared standardized coefficients; bias unpenalized',
            'standardization_rows': int(len(design)), 'training_motifs': int(len(labels)),
            'optimization': {'success': bool(result.success), 'status': int(result.status),
                             'message': str(result.message), 'iterations': int(result.nit),
                             'function_evaluations': int(result.nfev), 'maximum_iterations': 1000,
                             'penalized_mean_bce': value,
                             'unpenalized_mean_bce': float((np.logaddexp(0., logits)-y*logits).mean()),
                             'maximum_absolute_gradient': float(np.max(np.abs(gradient))),
                             'gradient': gradient.tolist(), 'trace': trace,
                             'unfavorable_or_maxiteration_endpoint_retained': True},
            'validation_or_test_used': False, 'direct_forecast_or_state_posterior_input': False}


def predict_logistic(own, neighbor, masses, fit):
    design, names = logistic_features(own, neighbor, masses)
    require(names == fit['feature_names'], 'Logistic feature identity changed')
    mean, scale, weights = (np.asarray(fit[k], dtype=np.float64) for k in ('mean', 'scale', 'coefficients'))
    require(mean.shape == scale.shape == weights.shape == (design.shape[1],)
            and np.isfinite(mean).all() and np.isfinite(scale).all() and np.all(scale > 0)
            and np.isfinite(weights).all() and np.isfinite(fit['intercept']), 'Invalid saved logistic fit')
    result = sigmoid(((design-mean)/scale) @ weights + float(fit['intercept']))
    return result.reshape(len(own), 8)
