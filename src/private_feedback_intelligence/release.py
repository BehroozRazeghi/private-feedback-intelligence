# SPDX-License-Identifier: Apache-2.0
"""From labelled records to a differentially private release.

The statistic is a grid: for every theme, window and (optionally) segment, the number of distinct users with at
least one piece of feedback in that cell. Before counting, each user is limited to ``cap`` cells in total across
the whole grid; a user with more keeps a random ``cap`` of them. Adding or removing any one user then changes at
most ``cap`` cells, each by exactly one, whatever that user wrote and however much. Independent integer noise is
added to every cell of the grid, including the empty ones.

    privacy unit      one user, with all of their feedback in all windows
    released          the noisy grid and the public parameters (themes, windows, segments, cap, epsilon, mechanism)
    never released    exact counts, the number of users, how many records the cap removed: these are in
                      ``Diagnostics``, which is for the curator and is not private

Everything computed from the noisy grid afterwards (totals, shares, rankings, spikes) is post-processing and costs
no additional privacy.
"""
from __future__ import annotations

import hashlib
import random
import secrets
import statistics
from dataclasses import dataclass, field
from typing import Iterable

from .dp import Ledger, Noise, system_rng

Cell = tuple[str, str, str | None]          # (theme, window, segment)


def bound_contributions(items: Iterable[tuple[str, Cell]], cap: int | None, seed: str = '') -> tuple[dict[Cell, int], dict]:
    """Distinct users per cell after limiting every user to ``cap`` cells. ``items`` are (user, cell) pairs.

    The choice of which cells a user keeps depends only on that user's own cells and on ``seed``, never on other
    users, which is what the sensitivity argument needs. For the same reason ``seed`` must not be derived from the
    data (a hash of the file would change every user's selection when one user is added): ``make_release`` draws a
    fresh random seed unless one is given. ``cap=None`` applies no limit (not private; for reference).
    """
    per_user: dict[str, set[Cell]] = {}
    n_items = 0
    for user, cell in items:
        per_user.setdefault(user, set()).add(cell)
        n_items += 1
    counts: dict[Cell, int] = {}
    kept = total = limited = 0
    for user, cells in per_user.items():
        total += len(cells)
        chosen = sorted(cells, key=lambda c: (c[0], c[1], c[2] or ''))
        if cap is not None and len(chosen) > cap:
            limited += 1
            rng = random.Random(hashlib.sha256(f'{seed}|{user}'.encode()).digest())
            chosen = rng.sample(chosen, cap)
        kept += len(chosen)
        for cell in chosen:
            counts[cell] = counts.get(cell, 0) + 1
    return counts, {'users': len(per_user), 'records': n_items, 'user_cells': total, 'user_cells_kept': kept, 'users_limited_by_cap': limited,
                    'share_of_user_cells_kept': kept / total if total else 1.0}


@dataclass
class Release:
    themes: list[str]
    windows: list[str]
    segments: list[str | None]
    values: dict[Cell, int]                    # noisy counts for every cell of the grid
    noise: dict                                # Noise.describe()
    meta: dict = field(default_factory=dict)

    def value(self, theme: str, window: str, segment: str | None = None) -> int:
        return self.values[(theme, window, segment)]

    def series(self, theme: str, segment: str | None = '*') -> list[int]:
        """Noisy count per window for a theme; ``segment='*'`` sums over segments."""
        segs = self.segments if segment == '*' else [segment]
        return [sum(self.values[(theme, w, s)] for s in segs) for w in self.windows]

    def totals(self, segment: str | None = '*') -> dict[str, int]:
        return {t: sum(self.series(t, segment)) for t in self.themes}

    def total_std(self, segment: str | None = '*') -> float:
        """Standard deviation of the noise in a theme total (noise adds up over the cells summed)."""
        cells = len(self.windows) * (len(self.segments) if segment == '*' else 1)
        return self.noise['noise_std'] * cells ** 0.5

    def ranking(self, segment: str | None = '*', exclude: tuple[str, ...] = ()) -> list[tuple[str, int]]:
        return sorted(((t, v) for t, v in self.totals(segment).items() if t not in exclude), key=lambda kv: -kv[1])

    def shares(self, exclude: tuple[str, ...] = ()) -> dict[str, float]:
        tot = {t: max(v, 0) for t, v in self.totals().items() if t not in exclude}
        s = sum(tot.values())
        return {t: (v / s if s else 0.0) for t, v in tot.items()}

    def spikes(self, z: float = 3.0, ratio: float = 1.5, exclude: tuple[str, ...] = ()) -> list[dict]:
        return find_spikes({t: self.series(t) for t in self.themes if t not in exclude}, self.windows, self.noise['noise_std'] * len(self.segments) ** 0.5, z, ratio)

    def to_dict(self) -> dict:
        return {'themes': self.themes, 'windows': self.windows, 'segments': self.segments, 'noise': self.noise, 'meta': self.meta,
                'cells': [{'theme': t, 'window': w, 'segment': s, 'count': v} for (t, w, s), v in self.values.items()]}

    @classmethod
    def from_dict(cls, d: dict) -> 'Release':
        return cls(d['themes'], d['windows'], d['segments'], {(c['theme'], c['window'], c['segment']): c['count'] for c in d['cells']}, d['noise'], d.get('meta', {}))


def find_spikes(series: dict[str, list[int]], windows: list[str], noise_std: float, z: float = 3.0, ratio: float = 1.5) -> list[dict]:
    """Windows in which a theme stands clearly above its usual level. The usual level is the median of the theme's
    other windows; "clearly" means by more than ``z`` standard deviations of counting plus privacy noise, and by
    at least the factor ``ratio``. With ``noise_std=0`` the same rule applies to exact counts."""
    out = []
    for theme, values in series.items():
        for i, v in enumerate(values):
            others = values[:i] + values[i + 1:]
            if not others:
                continue
            base = max(statistics.median(others), 0.0)
            spread = (max(base, 1.0) + 2 * noise_std ** 2) ** 0.5
            if v - base > z * spread and v >= ratio * max(base, 1.0):
                out.append({'theme': theme, 'window': windows[i], 'count': v, 'usual': base, 'z': round((v - base) / spread, 2)})
    return out


def grid(themes: list[str], windows: list[str], segments: list[str | None]) -> list[Cell]:
    return [(t, w, s) for t in themes for w in windows for s in segments]


def exact_counts(records, labels: list[str], themes: list[str], windows: list[str], segments: list[str | None] | None = None, cap: int | None = None, seed: str = ''):
    """Distinct users per cell without noise, with or without the cap. NOT private: for evaluation and diagnostics."""
    segments = segments or [None]
    allowed = set(grid(themes, windows, segments))
    items = [(r.user, (lab, r.window, r.segment if segments != [None] else None)) for r, lab in zip(records, labels)]
    counts, diag = bound_contributions((it for it in items if it[1] in allowed), cap, seed)
    return {c: counts.get(c, 0) for c in grid(themes, windows, segments)}, diag


def make_release(records, labels: list[str], themes: list[str], windows: list[str], noise: Noise, segments: list[str | None] | None = None,
                 rng: random.Random | None = None, ledger: Ledger | None = None, seed: str | None = None, note: str = '') -> tuple[Release, dict]:
    """The private release and the curator's diagnostics. The ledger, when given, is charged before noise is drawn."""
    segments = segments or [None]
    if seed is None:
        seed = secrets.token_hex(16)                 # independent of the data; see bound_contributions
    counts, diag = exact_counts(records, labels, themes, windows, segments, noise.cap, seed)
    if ledger is not None:
        ledger.charge(noise, note)
    rng = rng or system_rng()
    values = {cell: counts[cell] + noise.sample(rng) for cell in grid(themes, windows, segments)}
    meta = {'privacy_unit': 'user', 'adjacency': 'add or remove all feedback of one user', 'statistic': 'distinct users per theme, window and segment',
            'cells': len(values), 'cap': noise.cap}
    return Release(themes, windows, segments, values, noise.describe(), meta), diag
