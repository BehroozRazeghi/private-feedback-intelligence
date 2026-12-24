# SPDX-License-Identifier: Apache-2.0
"""Differential privacy primitives: exact integer noise, calibration, and a budget ledger.

Everything released by this package is an integer count plus integer noise. The samplers below draw from the
discrete Laplace and discrete Gaussian distributions with integer and rational arithmetic only (Canonne, Kamath and
Steinke, "The Discrete Gaussian for Differential Privacy", 2020), so the floating-point attacks on textbook Laplace
noise do not apply.

    discrete Laplace, scale b = sensitivity_1 / epsilon      gives epsilon-DP
    discrete Gaussian, variance sigma^2                      gives rho-zCDP with rho = sensitivity_2^2 / (2 sigma^2),
                                                             which implies (rho + 2 sqrt(rho ln(1/delta)), delta)-DP

``fast_noise`` draws from the same two distributions with numpy, for benchmarks that need millions of draws; a
test checks that it matches the exact samplers.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

LAPLACE, GAUSSIAN = 'laplace', 'gaussian'


def system_rng() -> random.Random:
    """Operating-system entropy. Use this for real releases; a seeded ``random.Random`` is for tests and benchmarks."""
    return random.SystemRandom()


def _bernoulli(rng: random.Random, p: Fraction) -> bool:
    return rng.randrange(p.denominator) < p.numerator


def _bernoulli_exp(rng: random.Random, gamma: Fraction) -> bool:
    """True with probability exp(-gamma), for a rational gamma >= 0, without computing exp."""
    while gamma > 1:
        if not _bernoulli_exp(rng, Fraction(1)):
            return False
        gamma -= 1
    k = 1
    while _bernoulli(rng, gamma / k):
        k += 1
    return k % 2 == 1


def discrete_laplace(rng: random.Random, scale: Fraction) -> int:
    """An integer X with P(X = x) proportional to exp(-|x| / scale)."""
    s, t = scale.numerator, scale.denominator
    while True:
        u = rng.randrange(s)
        if not _bernoulli_exp(rng, Fraction(u, s)):
            continue
        v = 0
        while _bernoulli_exp(rng, Fraction(1)):
            v += 1
        y = (u + s * v) // t
        negative = rng.randrange(2) == 1
        if negative and y == 0:
            continue
        return -y if negative else y


def discrete_gaussian(rng: random.Random, sigma2: Fraction) -> int:
    """An integer X with P(X = x) proportional to exp(-x^2 / (2 sigma^2))."""
    t = math.isqrt(sigma2.numerator // sigma2.denominator) + 1
    while True:
        y = discrete_laplace(rng, Fraction(t))
        gamma = (abs(y) - sigma2 / t) ** 2 / (2 * sigma2)
        if _bernoulli_exp(rng, gamma):
            return y


def to_fraction(x: float | int | str | Fraction) -> Fraction:
    """Parameters arrive as floats from the command line; '0.1' must mean one tenth, not its binary neighbour."""
    return x if isinstance(x, Fraction) else Fraction(str(x))


def rho_for(epsilon: float, delta: float) -> float:
    """The largest zCDP parameter rho whose standard conversion gives (epsilon, delta)-DP."""
    if not 0 < delta < 1:
        raise ValueError('delta must be between 0 and 1')
    log = math.log(1 / delta)
    return (math.sqrt(log + epsilon) - math.sqrt(log)) ** 2


def epsilon_for(rho: float, delta: float) -> float:
    return rho + 2 * math.sqrt(rho * math.log(1 / delta)) if rho > 0 else 0.0


@dataclass(frozen=True)
class Noise:
    """A calibrated noise distribution for a vector query in which one user changes at most ``cap`` coordinates by
    one each (L1 sensitivity ``cap``, L2 sensitivity ``sqrt(cap)``)."""
    mechanism: str
    epsilon: float
    delta: float
    cap: int
    scale: Fraction            # Laplace scale b, or Gaussian variance sigma^2
    rho: float                 # zCDP cost (Gaussian); 0 for Laplace

    @classmethod
    def calibrate(cls, mechanism: str, epsilon: float, cap: int, delta: float = 0.0) -> 'Noise':
        if epsilon <= 0 or cap < 1:
            raise ValueError('epsilon must be positive and the cap at least 1')
        if mechanism == LAPLACE:
            return cls(LAPLACE, epsilon, 0.0, cap, Fraction(cap) / to_fraction(epsilon), 0.0)
        if mechanism == GAUSSIAN:
            rho = rho_for(epsilon, delta)
            sigma2 = Fraction(cap) / (2 * Fraction(rho).limit_denominator(10 ** 9))
            sigma2 = Fraction(math.ceil(sigma2 * 10 ** 6), 10 ** 6)          # rounded up: never less noise than calibrated
            return cls(GAUSSIAN, epsilon, delta, cap, sigma2, cap / (2 * float(sigma2)))
        raise ValueError("mechanism must be 'laplace' or 'gaussian'")

    def sample(self, rng: random.Random) -> int:
        return discrete_laplace(rng, self.scale) if self.mechanism == LAPLACE else discrete_gaussian(rng, self.scale)

    @property
    def std(self) -> float:
        if self.mechanism == GAUSSIAN:
            return math.sqrt(float(self.scale))
        q = math.exp(-1 / float(self.scale))
        return math.sqrt(2 * q) / (1 - q)

    def tail(self, k: int) -> float:
        """P(|noise| > k), from the closed form (Laplace) or by summing the probability mass function (Gaussian)."""
        if self.mechanism == LAPLACE:
            q = math.exp(-1 / float(self.scale))
            return 2 * q ** (k + 1) / (1 + q)
        sigma2 = float(self.scale)
        reach = int(12 * math.sqrt(sigma2)) + 12
        mass = [math.exp(-x * x / (2 * sigma2)) for x in range(reach + 1)]
        total = mass[0] + 2 * sum(mass[1:])
        return 2 * sum(mass[k + 1:]) / total

    def interval(self, level: float = 0.95) -> int:
        """The smallest k with P(|noise| <= k) >= level: the half-width of the interval shown next to a count."""
        k = 0
        while self.tail(k) > 1 - level:
            k += 1
        return k

    def describe(self) -> dict:
        d = {'mechanism': f'discrete {self.mechanism}', 'epsilon': self.epsilon, 'cap': self.cap, 'noise_std': round(self.std, 3), 'interval_95': self.interval()}
        if self.mechanism == GAUSSIAN:
            d.update(delta=self.delta, sigma2=float(self.scale), rho=self.rho)
        else:
            d['scale'] = float(self.scale)
        return d


def fast_noise(noise: Noise, size, generator):
    """numpy draws from the same distributions as ``Noise.sample``. For simulation only: it uses floating point."""
    import numpy as np
    if noise.mechanism == LAPLACE:
        p = 1 - math.exp(-1 / float(noise.scale))
        return generator.geometric(p, size) - generator.geometric(p, size)
    sigma2 = float(noise.scale)
    t = math.isqrt(int(sigma2)) + 1
    n = int(np.prod(size))
    out = np.empty(0, dtype=np.int64)
    p = 1 - math.exp(-1 / t)
    while out.size < n:
        y = generator.geometric(p, 2 * n) - generator.geometric(p, 2 * n)
        keep = generator.random(2 * n) < np.exp(-((np.abs(y) - sigma2 / t) ** 2) / (2 * sigma2))
        out = np.concatenate([out, y[keep]])
    return out[:n].reshape(size)


class BudgetExceeded(Exception):
    pass


class Ledger:
    """What has been spent on one dataset. Pure-DP releases add their epsilon; Gaussian releases add their rho and
    are converted together at the ledger's delta. A release that would pass the total is refused before any noise
    is drawn. The ledger is a JSON file you keep with the dataset; it contains parameters, never data."""

    def __init__(self, path: str | Path, epsilon_total: float | None = None, delta: float = 1e-6, dataset: str | None = None):
        self.path = Path(path)
        if self.path.exists():
            self.data = json.loads(self.path.read_text())
            if dataset and self.data.get('dataset') not in (None, dataset):
                raise ValueError(f'this ledger belongs to dataset {self.data["dataset"]}, not {dataset}')
        else:
            if epsilon_total is None:
                raise ValueError('a new ledger needs a total epsilon')
            self.data = {'dataset': dataset, 'epsilon_total': epsilon_total, 'delta': delta, 'entries': []}

    def spent(self, extra_epsilon: float = 0.0, extra_rho: float = 0.0) -> float:
        pure = sum(e['epsilon'] for e in self.data['entries'] if e['mechanism'] == LAPLACE) + extra_epsilon
        rho = sum(e['rho'] for e in self.data['entries'] if e['mechanism'] == GAUSSIAN) + extra_rho
        return pure + epsilon_for(rho, self.data['delta'])

    @property
    def remaining(self) -> float:
        return self.data['epsilon_total'] - self.spent()

    def charge(self, noise: Noise, note: str = '') -> dict:
        after = self.spent(noise.epsilon if noise.mechanism == LAPLACE else 0.0, noise.rho)
        if noise.mechanism == GAUSSIAN and noise.delta > self.data['delta'] * (1 + 1e-9):
            raise BudgetExceeded(f'the release uses delta {noise.delta}, above the ledger\'s {self.data["delta"]}')
        if after > self.data['epsilon_total'] * (1 + 1e-9):
            raise BudgetExceeded(f'this release would bring the total to epsilon {after:.4g}; the budget is {self.data["epsilon_total"]:.4g} '
                                 f'and {self.spent():.4g} is already spent')
        entry = {'time': time.strftime('%Y-%m-%dT%H:%M:%S'), 'mechanism': noise.mechanism, 'epsilon': noise.epsilon, 'rho': noise.rho, 'cap': noise.cap, 'note': note}
        self.data['entries'].append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1) + '\n')
        return entry

    def summary(self) -> dict:
        return {'dataset': self.data.get('dataset'), 'epsilon_total': self.data['epsilon_total'], 'delta': self.data['delta'], 'spent': round(self.spent(), 6),
                'remaining': round(self.remaining, 6), 'releases': len(self.data['entries'])}
