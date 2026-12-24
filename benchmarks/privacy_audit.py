#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Attack the release and measure what leaks: an empirical lower bound on epsilon, on real data.

The two neighbouring datasets are the real feedback with and without its most active user. Each mechanism is run
many times on both, an attacker who knows everything except whether that user is present applies a threshold test
to the noisy counts of the user's cells, and the observed error rates give a lower bound on epsilon that holds
with 95% confidence.

    product            the release as shipped: cap on cells per user, exact integer noise calibrated to the cap
    no cap             distinct users per cell without the global cap, noise calibrated as if one user changed one cell
    record counts      feedback records per cell, noise calibrated as if one user wrote one record ("event-level")

The last two are the usual ways to get this wrong. They claim the same epsilon as the product.

    python benchmarks/privacy_audit.py            # writes results/privacy_audit.json, about a minute
"""
import random

import numpy as np
from _common import THEMES, WINDOWS, load, write_result

from private_feedback_intelligence.audit import epsilon_lower_bound
from private_feedback_intelligence.dp import GAUSSIAN, LAPLACE, Noise, fast_noise
from private_feedback_intelligence.release import exact_counts

RUNS_PER_DATASET, CAP, DELTA = 100_000, 4, 1e-6


def main():
    records, labels, _ = load()
    cells_of: dict = {}
    for r, lab in zip(records, labels):
        cells_of.setdefault(r.user, set()).add((lab, r.window, None))
    target = max(cells_of, key=lambda u: (len(cells_of[u]), u))
    n_records = sum(r.user == target for r in records)
    without = [(r, lab) for r, lab in zip(records, labels) if r.user != target]
    rec0, lab0 = [x[0] for x in without], [x[1] for x in without]
    out = {'runs_per_dataset': RUNS_PER_DATASET, 'confidence': 0.95, 'target_user': {'records': n_records, 'distinct_cells': len(cells_of[target])},
           'neighbouring_datasets': 'all feedback, with and without the user who touches the most cells', 'mechanisms': []}

    def add(name, claimed, delta, with_stat, without_stat, shift, note):
        res = epsilon_lower_bound(with_stat, without_stat, delta)
        out['mechanisms'].append({'name': name, 'claimed_epsilon': claimed, 'delta': delta, 'shift_caused_by_the_user': shift, 'note': note, **res,
                                  'holds': res['epsilon_lower_bound'] <= claimed})
        print(f'{name:<34} claimed {claimed:<4} empirical lower bound {res["epsilon_lower_bound"]:.2f}  (TPR {res["true_positive_rate"]:.3f}, FPR {res["false_positive_rate"]:.5f})', flush=True)

    # the product: the same functions make_release calls (exact_counts with the cap, then Noise.sample per cell)
    with_c, _ = exact_counts(records, labels, THEMES, WINDOWS, cap=CAP, seed='audit')
    without_c, _ = exact_counts(rec0, lab0, THEMES, WINDOWS, cap=CAP, seed='audit')
    kept = [c for c in with_c if with_c[c] != without_c[c]]
    assert len(kept) == CAP and all(with_c[c] - without_c[c] == 1 for c in kept)
    base = [without_c[c] for c in kept]                               # the attacker knows every other user's data
    for mech, eps in ((LAPLACE, 0.5), (LAPLACE, 1.0), (LAPLACE, 2.0), (GAUSSIAN, 1.0)):
        noise = Noise.calibrate(mech, eps, CAP, DELTA)
        rng = random.Random(f'audit-{mech}-{eps}')
        if mech == LAPLACE:       # the likelihood-ratio test for Laplace noise: in how many of the user's cells is the output above the count without them
            stat = lambda xs: sum(1 if x > b else -1 for x, b in zip(xs, base))                                      # noqa: E731
            attack = 'counts in how many of the cells the output exceeds the count without the user (the likelihood-ratio test)'
        else:
            stat, attack = sum, 'sums the cells (the likelihood-ratio test for Gaussian noise)'
        draw = lambda counts: [stat([counts[c] + noise.sample(rng) for c in kept]) for _ in range(RUNS_PER_DATASET)]   # noqa: E731
        add(f'product, discrete {mech}', eps, noise.delta, draw(with_c), draw(without_c), CAP, f'cap {CAP}; the attacker {attack}')

    gen = np.random.default_rng(7)
    unit = Noise.calibrate(LAPLACE, 1.0, 1)
    full_with, _ = exact_counts(records, labels, THEMES, WINDOWS)
    full_without, _ = exact_counts(rec0, lab0, THEMES, WINDOWS)
    cells = sorted(cells_of[target])
    base1, base0 = sum(full_with[c] for c in cells), sum(full_without[c] for c in cells)
    noise_sum = lambda: fast_noise(unit, (RUNS_PER_DATASET, len(cells)), gen).sum(1)                                 # noqa: E731
    add('no cap, noise for one cell', 1.0, 0.0, base1 + noise_sum(), base0 + noise_sum(), base1 - base0, 'distinct users per cell, each user unlimited')
    rc1 = sum(1 for r, lab in zip(records, labels) if (lab, r.window, None) in set(cells))
    rc0 = sum(1 for r, lab in zip(rec0, lab0) if (lab, r.window, None) in set(cells))
    add('record counts, noise for one record', 1.0, 0.0, rc1 + noise_sum(), rc0 + noise_sum(), rc1 - rc0, 'records per cell, each user unlimited')
    write_result('privacy_audit.json', out)


if __name__ == '__main__':
    main()
