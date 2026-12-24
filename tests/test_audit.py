import importlib.util
import math
import random

import pytest

from private_feedback_intelligence.audit import clopper_pearson_upper, epsilon_lower_bound
from private_feedback_intelligence.dp import LAPLACE, Noise


def test_clopper_pearson():
    assert clopper_pearson_upper(0, 100, 0.05) == pytest.approx(1 - 0.05 ** (1 / 100), abs=1e-4)       # the "rule of three" case
    assert clopper_pearson_upper(100, 100, 0.05) == 1.0
    assert 0.5 < clopper_pearson_upper(50, 100, 0.05) < 0.62
    assert clopper_pearson_upper(5, 1000, 0.05) < clopper_pearson_upper(5, 1000, 0.001)


needs_numpy = pytest.mark.skipif(importlib.util.find_spec('numpy') is None, reason='the audit needs numpy')


def draws(noise, shift, n, seed):
    rng = random.Random(seed)
    return [shift + noise.sample(rng) for _ in range(n)]


@needs_numpy
def test_a_correct_mechanism_stays_under_its_claim():
    noise = Noise.calibrate(LAPLACE, 1.0, 1)
    res = epsilon_lower_bound(draws(noise, 1, 20_000, 1), draws(noise, 0, 20_000, 2))
    assert 0.5 < res['epsilon_lower_bound'] <= 1.0                    # close to the claim, never above it


@needs_numpy
def test_a_miscalibrated_mechanism_is_caught():
    noise = Noise.calibrate(LAPLACE, 1.0, 1)                          # claims epsilon 1 for a change of one ...
    res = epsilon_lower_bound(draws(noise, 6, 20_000, 3), draws(noise, 0, 20_000, 4))      # ... but the user moved the count by six
    assert res['epsilon_lower_bound'] > 3.0


@needs_numpy
def test_identical_distributions_give_no_evidence():
    noise = Noise.calibrate(LAPLACE, 1.0, 1)
    res = epsilon_lower_bound(draws(noise, 0, 5000, 5), draws(noise, 0, 5000, 6))
    assert res['epsilon_lower_bound'] < 0.15 and not math.isnan(res['epsilon_lower_bound'])
