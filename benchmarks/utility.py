#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""What privacy costs in accuracy, on real feedback.

The target is the exact number of distinct users per complaint theme and day, from the human labels, with no cap
and no noise. Each part below compares a private release with that target over many independent noise draws:

    epsilon       error against the privacy parameter, for both mechanisms
    cap           the contribution cap: a low cap discards real feedback (bias), a high cap needs more noise
    segments      the same release split by airline: how small can a segment be?
    users         the same release on random subsets of the users: how many users does a given epsilon need?
    decomposition error from the classifier, from the cap and from the noise, separately and together
    spikes        is the real surge in cancellation complaints still found?

Noise is drawn with the numpy sampler (same distributions as the exact sampler the product uses; see the tests).

    python benchmarks/utility.py            # writes results/utility.json, a few seconds
"""
import json

import numpy as np
from _common import AIRLINES, COMPLAINTS, RUNS, THEMES, WINDOWS, load, write_result

from private_feedback_intelligence.dp import GAUSSIAN, LAPLACE, Noise, fast_noise
from private_feedback_intelligence.release import exact_counts, find_spikes

DRAWS, DELTA, CAP = 400, 1e-6, 4
K = [THEMES.index(t) for t in COMPLAINTS]
rng = np.random.default_rng(20261224)


def array(counts, segments=(None,)):
    return np.array([[[counts[(t, w, s)] for s in segments] for w in WINDOWS] for t in THEMES], dtype=float)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def measure(noisy, truth):
    """``noisy``: draws x themes x windows; ``truth``: themes x windows. Complaint themes only."""
    n, t = noisy[:, K, :], truth[K, :]
    tot_n, tot_t = n.sum(2), t.sum(1)
    top3 = set(np.argsort(-tot_t)[:3])
    share_t = tot_t / tot_t.sum()
    share_n = np.clip(tot_n, 0, None)
    share_n = share_n / np.maximum(share_n.sum(1, keepdims=True), 1)
    rel = np.abs(tot_n - tot_t) / np.maximum(tot_t, 1)
    per_release = np.abs(n - t).mean((1, 2))                     # one number per release: how far that release is from the target on average
    return {'cell_mean_absolute_error': float(np.abs(n - t).mean()), 'cell_error_p05': float(np.percentile(per_release, 5)), 'cell_error_p95': float(np.percentile(per_release, 95)),
            'total_relative_error_median_theme': float(np.median(rel.mean(0))),
            'total_relative_error_smallest_theme': float(rel.mean(0)[np.argmin(tot_t)]), 'total_relative_error_largest_theme': float(rel.mean(0)[np.argmax(tot_t)]),
            'top3_themes_correct': float(np.mean([set(np.argsort(-row)[:3]) == top3 for row in tot_n])),
            'rank_correlation': float(np.mean([spearman(row, tot_t) for row in tot_n])), 'share_total_variation': float(0.5 * np.abs(share_n - share_t).sum(1).mean())}


def release(base, noise, draws=DRAWS):
    return base[None] + fast_noise(noise, (draws,) + base.shape, rng)


def main():
    records, labels, _ = load()
    truth = array(exact_counts(records, labels, THEMES, WINDOWS)[0])[:, :, 0]
    capped = {c: array(exact_counts(records, labels, THEMES, WINDOWS, cap=c, seed='bench')[0])[:, :, 0] for c in (1, 2, 3, 4, 6, 8, 12, 18)}
    out = {'draws': DRAWS, 'delta_for_gaussian': DELTA, 'default_cap': CAP, 'target': 'distinct users per complaint theme and day, human labels, no cap, no noise',
           'cells': len(K) * len(WINDOWS), 'mean_true_cell': float(truth[K].mean()), 'true_theme_totals': {THEMES[k]: float(truth[k].sum()) for k in K}}

    out['epsilon'] = []
    for eps in (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10):
        for mech in (LAPLACE, GAUSSIAN):
            noise = Noise.calibrate(mech, eps, CAP, DELTA)
            out['epsilon'].append({'epsilon': eps, 'mechanism': mech, 'noise_std': noise.std, **measure(release(capped[CAP], noise), truth)})

    out['cap'] = []
    for eps in (0.2, 1):
        for mech in (LAPLACE, GAUSSIAN):
            for c, base in capped.items():
                noise = Noise.calibrate(mech, eps, c, DELTA)
                out['cap'].append({'epsilon': eps, 'mechanism': mech, 'cap': c, 'noise_std': noise.std, 'share_of_true_count_kept': float(base[K].sum() / truth[K].sum()),
                                   'bias_only_cell_error': float(np.abs(base[K] - truth[K]).mean()), **measure(release(base, noise), truth)})

    seg_truth = array(exact_counts(records, labels, THEMES, WINDOWS, AIRLINES)[0], AIRLINES)
    seg_base = array(exact_counts(records, labels, THEMES, WINDOWS, AIRLINES, cap=CAP, seed='bench')[0], AIRLINES)
    noise = Noise.calibrate(LAPLACE, 1, CAP)
    seg_noisy = seg_base[None] + fast_noise(noise, (DRAWS,) + seg_base.shape, rng)
    out['segments'] = {'epsilon': 1, 'cap': CAP, 'mechanism': LAPLACE, 'cells': int(seg_base.size), 'airlines': []}
    for j, a in enumerate(AIRLINES):
        m = measure(seg_noisy[:, :, :, j], seg_truth[:, :, j])
        out['segments']['airlines'].append({'airline': a, 'records': sum(r.segment == a for r in records), 'complaint_user_days': float(seg_truth[K, :, j].sum()), **m})

    users = sorted({r.user for r in records})
    out['users'] = []
    for frac in (0.05, 0.1, 0.25, 0.5, 1.0):
        for eps in (0.2, 1, 5):
            rows = []
            for rep in range(1 if frac == 1 else 12):
                keep = set(rng.choice(users, int(frac * len(users)), replace=False)) if frac < 1 else set(users)
                sub = [(r, lab) for r, lab in zip(records, labels) if r.user in keep]
                recs, labs = [x[0] for x in sub], [x[1] for x in sub]
                t = array(exact_counts(recs, labs, THEMES, WINDOWS)[0])[:, :, 0]
                b = array(exact_counts(recs, labs, THEMES, WINDOWS, cap=CAP, seed='bench')[0])[:, :, 0]
                rows.append(measure(release(b, Noise.calibrate(LAPLACE, eps, CAP), 100), t))
            spread = [r['total_relative_error_median_theme'] for r in rows]
            out['users'].append({'users': int(frac * len(users)), 'fraction': frac, 'epsilon': eps, 'subsets': len(rows), **{k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
                                 'total_relative_error_median_theme_min': float(min(spread)), 'total_relative_error_median_theme_max': float(max(spread))})

    preds = json.loads((RUNS / 'predictions.json').read_text()) if (RUNS / 'predictions.json').exists() else None
    noise = Noise.calibrate(LAPLACE, 1, CAP)
    parts = {'cap only': capped[CAP][None], 'noise only': release(truth, noise), 'cap and noise': release(capped[CAP], noise)}
    if preds:
        for name, key in (('keyword classifier', 'keywords'), ('trained classifier', 'model')):
            parts[f'{name} only'] = array(exact_counts(records, preds[key], THEMES, WINDOWS)[0])[:, :, 0][None]
            parts[f'{name}, cap and noise'] = release(array(exact_counts(records, preds[key], THEMES, WINDOWS, cap=CAP, seed='bench')[0])[:, :, 0], noise)
    out['decomposition'] = {'epsilon': 1, 'cap': CAP, 'mechanism': LAPLACE, 'parts': {k: measure(v, truth) for k, v in parts.items()}}

    series = {THEMES[k]: [int(x) for x in truth[k]] for k in K}
    real = {(s['theme'], s['window']) for s in find_spikes(series, WINDOWS, 0.0)}
    out['spikes'] = {'rule': 'more than 3 standard deviations above the median of the other days, and at least 1.5 times it', 'real_spikes': sorted(map(list, real)), 'by_epsilon': []}
    for eps in (0.05, 0.1, 0.2, 0.5, 1, 2, 5):
        noise = Noise.calibrate(LAPLACE, eps, CAP)
        noisy = release(capped[CAP], noise, 300)
        found_all = tp = fp = 0
        per = {key: 0 for key in real}
        for d in noisy:
            got = {(s['theme'], s['window']) for s in find_spikes({THEMES[k]: [int(x) for x in d[k]] for k in K}, WINDOWS, noise.std)}
            tp += len(got & real)
            fp += len(got - real)
            found_all += real <= got
            for key in got & real:
                per[key] += 1
        out['spikes']['by_epsilon'].append({'epsilon': eps, 'recall': tp / (300 * len(real)), 'false_alarms_per_release': fp / 300, 'all_real_spikes_found': found_all / 300,
                                            'found': {f'{t} {w}': n / 300 for (t, w), n in sorted(per.items())}})
    ex = THEMES.index('cancelled_flight')
    out['spikes']['example'] = {'theme': 'cancelled_flight', 'windows': WINDOWS, 'exact': [int(x) for x in truth[ex]], 'after_cap': [int(x) for x in capped[CAP][ex]], 'releases': []}
    for eps in (0.2, 1):
        noise = Noise.calibrate(LAPLACE, eps, CAP)
        out['spikes']['example']['releases'].append({'epsilon': eps, 'interval_95': noise.interval(), 'one_release': [int(x) for x in release(capped[CAP], noise, 1)[0][ex]]})
    for row in out['epsilon']:
        if row['mechanism'] == LAPLACE:
            print(f'eps {row["epsilon"]:<5} cell MAE {row["cell_mean_absolute_error"]:7.2f}  total rel err (median theme) {row["total_relative_error_median_theme"]:.3f}  '
                  f'top-3 right {row["top3_themes_correct"]:.2f}  share TV {row["share_total_variation"]:.3f}')
    write_result('utility.json', out)


if __name__ == '__main__':
    main()
