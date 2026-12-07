"""Causal empirical calendar evidence for Wikipedia recorded edits.

This is a Beta--Bernoulli model of hourly recorded presence, not a claim that
edit clocks are deterministic or that unrecorded events did not occur.
"""
from bisect import bisect_left
from collections import OrderedDict, defaultdict
from functools import lru_cache
import math

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def residue_opportunities(start, stop, period):
    """Counts in the half-open integer-hour interval; no timeline allocation."""
    return np.asarray([(stop - 1 - r) // period - (start - 1 - r) // period
                       for r in range(period)], dtype=np.int64)


@lru_cache(maxsize=1)
def _log_factorial():
    # Reusable arithmetic constants, not an estimator fit. The largest n+1
    # index is 673 under the locked 672-hour window.
    return np.asarray([math.lgamma(i+1) for i in range(674)], dtype=np.float64)


def posterior_components(start, stop, positive_hours, periods=(1, 24, 168)):
    """Ordered binary sequence evidence, with independent Beta(1,1) residues."""
    require(start <= stop, 'Negative calendar interval')
    require(stop-start <= 672, 'Calendar interval exceeds the locked 28-day window')
    if start == stop:
        return {'masses': np.asarray([1., 0., 0.]), 'available': False,
                'entropy': 0., 'opportunities': 0,
                'phase_probabilities': [np.full(p, .5) for p in periods]}
    positive = np.unique(np.asarray(positive_hours, dtype=np.int64))
    positive = positive[(positive >= start) & (positive < stop)]
    evidence, probabilities = [], []
    for period in periods:
        n = residue_opportunities(start, stop, period)
        k = np.bincount(positive % period, minlength=period)
        require((k <= n).all(), 'Positive hours exceed monitored opportunities')
        # B(k+1,n-k+1)/B(1,1). There is no binomial coefficient for the
        # likelihood of this ordered history, and no phantom pre-window rows.
        lf = _log_factorial()
        evidence.append(float(np.sum(lf[k]+lf[n-k]-lf[n+1])))
        probabilities.append((k.astype(float)+1)/(n.astype(float)+2))
    logp = np.asarray(evidence, dtype=np.float64)
    masses = np.exp(logp - logp.max())
    masses /= masses.sum()
    require(np.isfinite(masses).all() and np.all(masses >= 0), 'Invalid calendar posterior')
    return {'masses': masses, 'available': True,
            'entropy': -sum(float(p)*math.log2(float(p)) for p in masses if p > 0),
            'opportunities': int(stop-start), 'phase_probabilities': probabilities}


class StreamingClock:
    """History advances only through explicit post-score observe calls.

    The model population consists of a stationary hourly process, 24-hour
    phases and 168-hour phases. The stationary process supplies the raw neural
    channel; it is not a fabricated one-hour recurrence claim.
    """
    def __init__(self, spec, start_time):
        clock = spec.get('clock', {})
        self.periods = tuple(int(p) for p in clock.get('periods', [1, 24, 168]))
        require(self.periods == (1, 24, 168), 'Period family differs from the locked Wikipedia design')
        require(int(clock.get('bin_seconds', 3600)) == 3600, 'Calendar bin size differs from the locked design')
        require(tuple(clock.get('beta', [1., 1.])) == (1., 1.), 'Beta prior differs from the implemented analytic rule')
        require(np.allclose(clock.get('prior', [1/3]*3), [1/3]*3, atol=1e-15, rtol=0),
                'Period-model prior differs from the implemented uniform rule')
        self.window = int(clock.get('window_hours', 672))
        require(self.window == 672, 'Clock window differs from the locked 28-day design')
        self.start_time = int(start_time)
        # The first, potentially partial hour is not a completed monitored bin.
        self.start_hour = (self.start_time + 3599) // 3600
        self.pairs = defaultdict(list)
        self.positive_hours = defaultdict(list)
        self.source_counts = defaultdict(int)
        self.destination_counts = defaultdict(int)
        self.last_observed = None
        self.cache = OrderedDict()
        self.cache_cap = int(clock.get('max_cache_entries', 20000))
        self._queried_cutoff = None

    def observe(self, src, dst, t):
        src, dst, t = np.asarray(src), np.asarray(dst), np.asarray(t)
        require(src.shape == dst.shape == t.shape and src.ndim == 1, 'Observe arrays differ')
        require(all(x.dtype.kind in 'iu' for x in (src, dst, t)), 'Observe requires integer IDs/times')
        if not len(t):
            return
        require(np.all(np.diff(t) >= 0), 'Observe rows are not chronological')
        require(self.last_observed is None or int(t[0]) > self.last_observed,
                'A timestamp may not be split across committed batches')
        require(self._queried_cutoff is None or int(t[0]) >= self._queried_cutoff,
                'Cannot backfill a previously queried cutoff; restart causal history')
        for s, d, when in zip(src, dst, t):
            key, when = (int(s), int(d)), int(when)
            self.pairs[key].append(when)
            hours = self.positive_hours[key]
            hour = when // 3600
            if not hours or hours[-1] != hour:
                hours.append(hour)
            self.source_counts[key[0]] += 1
            self.destination_counts[key[1]] += 1
        self.last_observed = int(t[-1])
        self._queried_cutoff = None
        # Cache keys end before an uncommitted batch's first hour. An edit
        # observed during that hour cannot change those completed-bin rows.
        # A later cutoff-hour gets a new key, avoiding stale evidence.

    def _posterior(self, key, stop):
        start = max(self.start_hour, stop-self.window)
        stop = max(start, stop)
        history = self.positive_hours.get(key, ())
        a, b = bisect_left(history, start), bisect_left(history, stop)
        # Histories with the same binary positive-hour set have exactly the
        # same likelihood. In particular the many unseen negative pairs share
        # one empty-pattern entry, rather than rebuilding 193 residue rows for
        # each candidate identity. Counts/recency remain pair-specific below.
        positive = tuple(history[a:b])
        cache_key = (start, stop, positive)
        if cache_key in self.cache:
            self.cache.move_to_end(cache_key)
            return self.cache[cache_key]
        result = posterior_components(start, stop, positive, self.periods)
        self.cache[cache_key] = result
        if len(self.cache) > self.cache_cap:
            self.cache.popitem(last=False)
        return result

    def features(self, src, dst, query_t, cutoff_t):
        src, dst, query_t = np.broadcast_arrays(src, dst, query_t)
        require(src.ndim == 1 and all(np.asarray(x).dtype.kind in 'iu' for x in (src, dst, query_t)),
                'Clock queries require one-dimensional integer IDs/timestamps')
        cutoff = np.broadcast_to(np.asarray(cutoff_t), src.shape)
        require(cutoff.dtype.kind in 'iu' and np.all(query_t >= cutoff), 'Invalid clock cutoff')
        require(self.last_observed is None or np.all(cutoff > self.last_observed),
                'Current/same-time events leaked into clock before scoring')
        if len(cutoff):
            value = int(np.max(cutoff))
            self._queried_cutoff = value if self._queried_cutoff is None else max(value, self._queried_cutoff)
        keys = ('masses', 'available', 'entropy', 'opportunities', 'soft', 'hard', 'equal',
                'daily', 'weekly', 'stationary', 'frequency', 'frequency7d', 'recency',
                'popularity', 'source_activity', 'edgebank', 'edgebank7d', 'pair_count',
                'unseen_pair', 'history_stop_hour')
        result = {key: [] for key in keys}
        for s, d, when, cut in zip(src, dst, query_t, cutoff):
            s, d, when, cut = int(s), int(d), int(when), int(cut)
            key, hour = (s, d), when // 3600
            stop = min(hour, cut // 3600)
            posterior = self._posterior(key, stop)
            component = np.asarray([p[hour % period] for p, period in
                                    zip(posterior['phase_probabilities'], self.periods)])
            history = self.pairs.get(key, ())
            count = len(history)
            recent = count-bisect_left(history, when-7*86400)
            age = when-history[-1] if count else None
            row = {name: posterior[name] for name in ('masses', 'available', 'entropy', 'opportunities')}
            row.update(soft=float(posterior['masses'] @ component),
                       hard=float(component[int(posterior['masses'].argmax())]),
                       equal=float(component.mean()), stationary=float(component[0]),
                       daily=float(component[1]), weekly=float(component[2]),
                       frequency=float(count), frequency7d=float(recent),
                       recency=-float(age) if age is not None else -1.e30,
                       popularity=float(self.destination_counts.get(d, 0)),
                       source_activity=float(self.source_counts.get(s, 0)),
                       edgebank=float(count > 0), edgebank7d=float(recent > 0),
                       pair_count=count, unseen_pair=(count == 0), history_stop_hour=stop)
            for name in keys:
                result[name].append(row[name])
        for key in keys:
            result[key] = np.asarray(result[key])
        if not len(src):
            result['masses'] = np.empty((0, 3), dtype=np.float64)
        # Explicit aliases for saved-score comparisons and downstream adapters.
        result['calendar_soft'], result['calendar_hard'] = result['soft'], result['hard']
        result['calendar_equal'] = result['equal']
        return result


FEATURE_NAMES = ('log_pair_count', 'log_pair_count7d', 'recent_pair_1d', 'log_page_popularity',
                 'log_user_activity', 'stationary', 'daily', 'weekly', 'calendar_soft',
                 'calendar_hard', 'posterior_daily', 'posterior_weekly', 'entropy_bits',
                 'available', 'unseen_pair')


def logistic_features(features):
    """Small nonlinear history summaries; no text features or future labels."""
    age = -np.asarray(features['recency'], dtype=float)
    return np.column_stack((np.log1p(features['frequency']), np.log1p(features['frequency7d']),
        np.exp(-np.minimum(age, 1.e20)/86400.), np.log1p(features['popularity']),
        np.log1p(features['source_activity']), features['stationary'], features['daily'],
        features['weekly'], features['soft'], features['hard'], features['masses'][:, 1],
        features['masses'][:, 2], features['entropy'], features['available'], features['unseen_pair']))
