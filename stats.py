"""Uncertainty for small evaluation sets: bootstrap confidence intervals and exact sign tests.

With a few dozen test questions, one answer moves an average by several points. These helpers
put an interval around every score and every difference, so a report can say whether a gap is
larger than the noise. Resampling is seeded, so reports are reproducible.
"""
import math
import random

REPS = 2000


def _resample_means(values, reps, seed):
    try:
        import numpy as np
        arr = np.asarray(values, dtype=float)
        idx = np.random.default_rng(seed).integers(0, len(arr), size=(reps, len(arr)))
        return sorted(arr[idx].mean(axis=1).tolist())
    except ImportError:  # demo environment without NumPy: fewer resamples, same method
        rng = random.Random(seed)
        n = len(values)
        return sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(min(reps, 400)))


def bootstrap_ci(values, level=.95, reps=REPS, seed=0):
    """Mean and percentile bootstrap interval of per-question scores; None for fewer than 2 values."""
    values = [float(v) for v in values if v is not None]
    if len(values) < 2:
        return None
    means = _resample_means(values, reps, seed)
    lo = means[int((1 - level) / 2 * (len(means) - 1))]
    hi = means[int((1 + level) / 2 * (len(means) - 1))]
    return {'mean': sum(values) / len(values), 'lo': lo, 'hi': hi, 'n': len(values), 'level': level}


def paired_ci(a, b, level=.95, reps=REPS, seed=0):
    """Interval for mean(b - a) over questions scored by both systems (a, b: {id: score})."""
    ids = [i for i in a if i in b and a[i] is not None and b[i] is not None]
    return bootstrap_ci([b[i] - a[i] for i in ids], level, reps, seed)


def sign_test(better, worse):
    """Exact two-sided sign test on question-level wins and losses (ties are ignored)."""
    n = better + worse
    if n == 0:
        return 1.
    k = min(better, worse)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1., 2 * p)


def mean_sd(values):
    values = [float(v) for v in values]
    if not values:
        return None
    m = sum(values) / len(values)
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.
    return {'mean': m, 'sd': sd, 'n': len(values)}
