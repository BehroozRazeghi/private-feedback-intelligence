# SPDX-License-Identifier: Apache-2.0
"""An empirical check of the privacy claim.

A mechanism that is epsilon-DP limits how well anyone can tell two neighbouring datasets apart from its output: for
every test, (true positive rate) <= exp(epsilon) * (false positive rate) + delta. The audit runs a mechanism many
times on a dataset with one particular user and many times without, applies the best threshold test it can find,
and turns the observed error rates into a lower bound on epsilon that holds with the stated confidence
(Clopper-Pearson bounds on both rates). A correct mechanism can never show a lower bound above its claimed epsilon,
except by the chance the confidence level allows. An incorrect one, tested with the right user, does.

The bound is a floor, not the truth: a small value means this attack found nothing, not that nothing can be found.
"""
from __future__ import annotations

import math


def _beta_cf(a: float, b: float, x: float) -> float:
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10_000):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)), -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1 + num * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + num / c
            c = c if abs(c) > tiny else tiny
            step = d * c
            h *= step
        if abs(step - 1) < 1e-14:
            break
    return h


def _beta_inc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1) / (a + b + 2):
        return front * _beta_cf(a, b, x) / a
    return 1 - front * _beta_cf(b, a, 1 - x) / b


def _binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p)."""
    if k >= n or p <= 0:
        return 1.0
    if p >= 1:
        return 0.0
    return _beta_inc(n - k, k + 1, 1 - p)


def clopper_pearson_upper(k: int, n: int, alpha: float) -> float:
    """Upper confidence bound for a proportion with k successes in n trials."""
    if k >= n:
        return 1.0
    lo, hi = k / n, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if _binom_cdf(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def epsilon_lower_bound(with_user: list[float], without_user: list[float], delta: float = 0.0, confidence: float = 0.95, thresholds: int = 60) -> dict:
    """The largest epsilon lower bound over threshold tests "statistic >= t means the user is present".

    ``with_user`` and ``without_user`` are the test statistic over repeated runs of the mechanism on the two datasets.
    The error budget is split over all thresholds tried (a union bound), so the result holds at ``confidence``.
    """
    import numpy as np
    a, b = np.sort(np.asarray(with_user, dtype=float)), np.sort(np.asarray(without_user, dtype=float))
    pooled = np.concatenate([a, b])
    cuts = np.unique(np.quantile(pooled, np.linspace(0.01, 0.99, thresholds), method='nearest'))
    alpha = (1 - confidence) / (2 * len(cuts))
    best = {'epsilon_lower_bound': 0.0, 'threshold': None, 'true_positive_rate': None, 'false_positive_rate': None}
    for t in cuts:
        fn = int(np.searchsorted(a, t, side='left'))                     # user present, statistic below the threshold
        fp = int(len(b) - np.searchsorted(b, t, side='left'))            # user absent, statistic at or above it
        fnr_ub, fpr_ub = clopper_pearson_upper(fn, len(a), alpha), clopper_pearson_upper(fp, len(b), alpha)
        for num, den in ((1 - delta - fnr_ub, fpr_ub), (1 - delta - fpr_ub, fnr_ub)):
            if num > 0 and den > 0 and math.log(num / den) > best['epsilon_lower_bound']:
                best = {'epsilon_lower_bound': math.log(num / den), 'threshold': float(t), 'true_positive_rate': 1 - fn / len(a), 'false_positive_rate': fp / len(b)}
    best['runs_per_dataset'] = len(a)
    best['confidence'] = confidence
    return best
