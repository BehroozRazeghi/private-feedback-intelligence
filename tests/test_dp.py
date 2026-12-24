import math
import random
import statistics
from fractions import Fraction

import pytest

from private_feedback_intelligence.dp import (GAUSSIAN, LAPLACE, BudgetExceeded, Ledger, Noise, discrete_gaussian, discrete_laplace, epsilon_for,
                                              rho_for, to_fraction)


def test_discrete_laplace_matches_its_distribution():
    rng, scale = random.Random(1), Fraction(4)
    draws = [discrete_laplace(rng, scale) for _ in range(40_000)]
    q = math.exp(-1 / 4)
    assert all(isinstance(d, int) for d in draws)
    assert abs(statistics.mean(draws)) < 0.12
    assert statistics.pstdev(draws) == pytest.approx(math.sqrt(2 * q) / (1 - q), rel=0.03)
    assert sum(d == 0 for d in draws) / len(draws) == pytest.approx((1 - q) / (1 + q), abs=0.01)
    # the defining property: P(x) / P(x + 1) = exp(1 / scale)
    assert sum(d == 2 for d in draws) / sum(d == 3 for d in draws) == pytest.approx(math.exp(1 / 4), rel=0.08)


def test_discrete_laplace_with_a_scale_that_is_not_an_integer():
    """cap 3 at epsilon 2 gives scale 3/2; the rational path of the sampler has its own arithmetic."""
    rng, scale = random.Random(4), Fraction(3, 2)
    draws = [discrete_laplace(rng, scale) for _ in range(40_000)]
    q = math.exp(-2 / 3)
    assert abs(statistics.mean(draws)) < 0.05
    assert statistics.pstdev(draws) == pytest.approx(math.sqrt(2 * q) / (1 - q), rel=0.03)
    assert sum(d == 0 for d in draws) / len(draws) == pytest.approx((1 - q) / (1 + q), abs=0.01)
    assert sum(d == 1 for d in draws) / sum(d == 2 for d in draws) == pytest.approx(math.exp(2 / 3), rel=0.06)
    assert Noise.calibrate(LAPLACE, 2.0, 3).scale == scale


def test_discrete_gaussian_matches_its_distribution():
    rng, sigma2 = random.Random(2), Fraction(25)
    draws = [discrete_gaussian(rng, sigma2) for _ in range(30_000)]
    assert abs(statistics.mean(draws)) < 0.12
    assert statistics.pstdev(draws) == pytest.approx(5.0, rel=0.03)
    assert sum(abs(d) <= 5 for d in draws) / len(draws) == pytest.approx(0.729, abs=0.012)      # P(|N(0,25)| <= 5.5)


def test_samplers_use_no_floating_point_scale():
    assert to_fraction(0.1) == Fraction(1, 10)                       # the decimal the caller wrote, not its binary neighbour
    assert Noise.calibrate(LAPLACE, 0.1, 3).scale == Fraction(30)


def test_calibration():
    lap = Noise.calibrate(LAPLACE, 1.0, 4)
    assert lap.scale == 4 and lap.delta == 0 and lap.rho == 0
    g = Noise.calibrate(GAUSSIAN, 1.0, 4, 1e-6)
    assert epsilon_for(g.rho, 1e-6) <= 1.0 + 1e-9                    # rounding the variance up never weakens the guarantee
    assert float(g.scale) == pytest.approx(4 / (2 * rho_for(1.0, 1e-6)), rel=1e-4)
    assert Noise.calibrate(GAUSSIAN, 1.0, 16, 1e-6).std == pytest.approx(2 * g.std, rel=1e-3)    # grows with sqrt(cap) ...
    assert Noise.calibrate(LAPLACE, 1.0, 16).scale == 4 * lap.scale                               # ... Laplace with cap
    for bad in ((LAPLACE, 0, 1), (LAPLACE, 1, 0), ('uniform', 1, 1)):
        with pytest.raises(ValueError):
            Noise.calibrate(*bad)
    with pytest.raises(ValueError):
        Noise.calibrate(GAUSSIAN, 1.0, 1, 0.0)


def test_zcdp_conversion_round_trip():
    for eps in (0.1, 1.0, 5.0):
        assert epsilon_for(rho_for(eps, 1e-6), 1e-6) == pytest.approx(eps, rel=1e-9)


@pytest.mark.parametrize('mechanism', [LAPLACE, GAUSSIAN])
def test_interval_is_the_smallest_that_covers(mechanism):
    noise = Noise.calibrate(mechanism, 1.0, 4, 1e-6)
    k = noise.interval(0.95)
    assert noise.tail(k) <= 0.05 < noise.tail(k - 1)
    rng = random.Random(3)
    inside = sum(abs(noise.sample(rng)) <= k for _ in range(8000)) / 8000
    assert 0.94 <= inside <= 0.975


def test_fast_noise_agrees_with_the_exact_samplers():
    np = pytest.importorskip('numpy')
    from private_feedback_intelligence.dp import fast_noise
    for mechanism in (LAPLACE, GAUSSIAN):
        noise = Noise.calibrate(mechanism, 1.0, 4, 1e-6)
        fast = fast_noise(noise, 200_000, np.random.default_rng(0))
        assert fast.std() == pytest.approx(noise.std, rel=0.02) and abs(fast.mean()) < 0.1
        assert (np.abs(fast) > noise.interval()).mean() == pytest.approx(noise.tail(noise.interval()), abs=0.004)


def test_ledger_adds_up_and_refuses(tmp_path):
    path = tmp_path / 'ledger.json'
    ledger = Ledger(path, 2.0, 1e-6, 'customers')
    ledger.charge(Noise.calibrate(LAPLACE, 0.75, 3), 'weekly')
    ledger.charge(Noise.calibrate(LAPLACE, 0.75, 3), 'weekly')
    assert Ledger(path).spent() == pytest.approx(1.5) and Ledger(path).remaining == pytest.approx(0.5)
    with pytest.raises(BudgetExceeded):
        Ledger(path).charge(Noise.calibrate(LAPLACE, 0.75, 3))
    assert len(Ledger(path).data['entries']) == 2                    # the refused release left no trace
    Ledger(path).charge(Noise.calibrate(LAPLACE, 0.5, 3))            # exactly the remainder is allowed
    with pytest.raises(ValueError):
        Ledger(path, dataset='another population')
    with pytest.raises(ValueError):
        Ledger(tmp_path / 'new.json')                                # a new ledger needs a total


def test_ledger_composes_gaussian_releases_in_zcdp(tmp_path):
    ledger = Ledger(tmp_path / 'l.json', 3.0, 1e-6)
    g = Noise.calibrate(GAUSSIAN, 1.0, 4, 1e-6)
    ledger.charge(g)
    ledger.charge(g)
    assert ledger.spent() == pytest.approx(epsilon_for(2 * g.rho, 1e-6))
    assert 1.0 < ledger.spent() < 2.0                                # two Gaussian releases cost less than twice one
    ledger.charge(Noise.calibrate(LAPLACE, 0.5, 4))
    assert ledger.spent() == pytest.approx(epsilon_for(2 * g.rho, 1e-6) + 0.5)
    with pytest.raises(BudgetExceeded):
        ledger.charge(Noise.calibrate(GAUSSIAN, 1.0, 4, 1e-3))       # a weaker delta than the ledger promises
