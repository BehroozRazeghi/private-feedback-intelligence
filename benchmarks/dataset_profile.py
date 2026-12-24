#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""What the evaluation data looks like: volume, themes, days, and how unevenly users contribute.

    python benchmarks/dataset_profile.py            # writes results/dataset_profile.json
"""
from collections import Counter

from _common import AIRLINES, COMPLAINTS, THEMES, WINDOWS, load, write_result

from private_feedback_intelligence.ingest import contribution_profile
from private_feedback_intelligence.release import exact_counts


def main():
    records, labels, dropped = load()
    per_user, cells_per_user = Counter(r.user for r in records), {}
    for r, lab in zip(records, labels):
        cells_per_user.setdefault(r.user, set()).add((lab, r.window))
    cells = Counter(len(v) for v in cells_per_user.values())
    total_cells = sum(len(v) for v in cells_per_user.values())
    bins = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 10 ** 6)]
    counts, _ = exact_counts(records, labels, THEMES, WINDOWS)
    out = {'records': len(records), 'dropped': dropped, 'profile': contribution_profile(records), 'windows': WINDOWS,
           'records_per_window': [sum(r.window == w for r in records) for w in WINDOWS],
           'records_per_theme': {t: labels.count(t) for t in THEMES}, 'records_per_airline': {a: sum(r.segment == a for r in records) for a in AIRLINES},
           'users_per_theme': {t: sum(counts[(t, w, None)] for w in WINDOWS) for t in THEMES},
           'records_per_user_histogram': [{'from': a, 'to': None if b > 1000 else b, 'users': sum(n for k, n in Counter(per_user.values()).items() if a <= k <= b),
                                           'records': sum(k * n for k, n in Counter(per_user.values()).items() if a <= k <= b)} for a, b in bins],
           'cells_per_user': {'distribution': {str(k): cells[k] for k in sorted(cells)}, 'max': max(cells), 'mean': total_cells / len(cells_per_user),
                              'share_of_user_cells_kept_at_cap': {str(c): sum(min(len(v), c) for v in cells_per_user.values()) / total_cells for c in (1, 2, 3, 4, 6, 8, 12, 16)}},
           'complaint_user_days': {t: [counts[(t, w, None)] for w in WINDOWS] for t in COMPLAINTS}}
    p = out['profile']
    print(f'{out["records"]} records, {p["users"]} users, max {p["max"]} records from one user, {p["users_with_one_record"]} users with one record; '
          f'most cells for one user: {out["cells_per_user"]["max"]}')
    write_result('dataset_profile.json', out)


if __name__ == '__main__':
    main()
