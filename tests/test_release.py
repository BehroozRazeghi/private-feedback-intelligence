import json
import random

import pytest

from private_feedback_intelligence.dp import LAPLACE, BudgetExceeded, Ledger, Noise
from private_feedback_intelligence.ingest import Record
from private_feedback_intelligence.release import Release, bound_contributions, exact_counts, find_spikes, make_release

THEMES, WINDOWS = ['a', 'b', 'c', 'd'], ['w1', 'w2', 'w3', 'w4', 'w5']


def dataset(seed, users=60):
    rng = random.Random(seed)
    records, labels = [], []
    for u in range(users):
        for _ in range(rng.choice([1, 1, 1, 2, 3, 8, 20])):
            records.append(Record(f'u{u}', rng.choice(WINDOWS), 'text', rng.choice(['x', 'y'])))
            labels.append(rng.choice(THEMES))
    return records, labels


def test_counts_are_distinct_users_not_records():
    records = [Record('u1', 'w1', 't')] * 5 + [Record('u2', 'w1', 't')]
    counts, diag = exact_counts(records, ['a'] * 6, THEMES, WINDOWS)
    assert counts[('a', 'w1', None)] == 2 and diag['records'] == 6 and diag['users'] == 2
    assert len(counts) == len(THEMES) * len(WINDOWS)                 # every cell of the fixed grid is present, zeros included


@pytest.mark.parametrize('cap', [1, 2, 4])
@pytest.mark.parametrize('segments', [None, ['x', 'y']])
def test_removing_one_user_changes_at_most_cap_cells_by_one(cap, segments):
    """The sensitivity claim the noise is calibrated to, checked directly on random data."""
    for seed in range(15):
        records, labels = dataset(seed)
        full, _ = exact_counts(records, labels, THEMES, WINDOWS, segments, cap, 'fixed')
        for user in {r.user for r in records[:40]}:
            keep = [i for i, r in enumerate(records) if r.user != user]
            without, _ = exact_counts([records[i] for i in keep], [labels[i] for i in keep], THEMES, WINDOWS, segments, cap, 'fixed')
            diff = [full[c] - without[c] for c in full]
            assert all(d in (0, 1) for d in diff) and sum(diff) <= cap


def test_without_the_cap_one_user_can_move_many_cells():
    records, labels = dataset(3)
    heavy = max({r.user for r in records}, key=lambda u: sum(r.user == u for r in records))
    full, _ = exact_counts(records, labels, THEMES, WINDOWS)
    keep = [i for i, r in enumerate(records) if r.user != heavy]
    without, _ = exact_counts([records[i] for i in keep], [labels[i] for i in keep], THEMES, WINDOWS)
    assert sum(full[c] - without[c] for c in full) > 4


def test_selection_depends_only_on_the_user_and_the_seed():
    items = [('u1', (t, w, None)) for t in THEMES for w in WINDOWS]
    alone, _ = bound_contributions(items, 3, 's')
    crowd, _ = bound_contributions(items + [('u2', ('a', 'w1', None)), ('u3', ('b', 'w2', None))], 3, 's')
    mine = {c for c, v in alone.items() if v}
    assert len(mine) == 3
    assert all(crowd.get(c, 0) >= 1 for c in mine) and sum(crowd.values()) == 5
    seeds = {frozenset(c for c, v in bound_contributions(items, 3, f'seed {i}')[0].items() if v) for i in range(20)}
    assert len(seeds) > 5                                           # the choice is random in the seed, not a fixed prefix of the user's cells


def test_release_contains_only_the_noisy_grid(tmp_path):
    records, labels = dataset(1)
    noise = Noise.calibrate(LAPLACE, 1.0, 2)
    release, diag = make_release(records, labels, THEMES, WINDOWS, noise, rng=random.Random(0), seed='s')
    d = release.to_dict()
    assert set(d) == {'themes', 'windows', 'segments', 'noise', 'meta', 'cells'}
    assert len(d['cells']) == 20 and all(set(c) == {'theme', 'window', 'segment', 'count'} for c in d['cells'])
    text = json.dumps(d)
    for private in ('users_limited_by_cap', 'user_cells', 'share_of_user_cells_kept', 'records', '"users"'):
        assert private not in text
    assert 'users_limited_by_cap' in diag                           # the diagnostics are returned separately, to the curator
    again = Release.from_dict(json.loads(text))
    assert again.values == release.values and again.ranking() == release.ranking()


def test_noise_is_added_to_every_cell_including_empty_ones():
    release, _ = make_release([Record('u', 'w1', 't')], ['a'], THEMES, WINDOWS, Noise.calibrate(LAPLACE, 0.2, 1), rng=random.Random(5), seed='s')
    empty = [v for (t, w, s), v in release.values.items() if (t, w) != ('a', 'w1')]
    assert len(empty) == 19 and sum(v != 0 for v in empty) > 10


def test_ledger_is_charged_before_noise_and_a_refusal_releases_nothing(tmp_path):
    records, labels = dataset(2)
    ledger = Ledger(tmp_path / 'l.json', 1.0)

    class Exploding(random.Random):
        def random(self):
            raise AssertionError('noise was drawn for a release that should have been refused')
        getrandbits = randrange = random

    make_release(records, labels, THEMES, WINDOWS, Noise.calibrate(LAPLACE, 1.0, 2), ledger=ledger, seed='s')
    with pytest.raises(BudgetExceeded):
        make_release(records, labels, THEMES, WINDOWS, Noise.calibrate(LAPLACE, 0.5, 2), rng=Exploding(), ledger=ledger, seed='s')
    assert ledger.summary()['releases'] == 1


def test_totals_shares_ranking_and_segments():
    values = {(t, w, s): 0 for t in THEMES for w in WINDOWS for s in ('x', 'y')}
    values[('a', 'w1', 'x')], values[('a', 'w2', 'y')], values[('b', 'w1', 'x')], values[('c', 'w3', 'y')] = 30, 10, 20, -5
    r = Release(THEMES, WINDOWS, ['x', 'y'], values, {'noise_std': 2.0, 'cap': 2})
    assert r.totals() == {'a': 40, 'b': 20, 'c': -5, 'd': 0}
    assert r.totals('x') == {'a': 30, 'b': 20, 'c': 0, 'd': 0}
    assert r.ranking()[0] == ('a', 40) and r.ranking(exclude=('a',))[0] == ('b', 20)
    assert r.shares()['a'] == pytest.approx(40 / 60) and r.shares()['c'] == 0      # negative noisy totals count as zero
    assert r.total_std() == pytest.approx(2.0 * 10 ** 0.5) and r.total_std('x') == pytest.approx(2.0 * 5 ** 0.5)


def test_spike_rule():
    series = {'a': [30, 28, 33, 31, 120, 29], 'b': [5, 6, 4, 9, 5, 6]}
    windows = ['1', '2', '3', '4', '5', '6']
    assert [(s['theme'], s['window']) for s in find_spikes(series, windows, 0.0)] == [('a', '5')]
    assert [(s['theme'], s['window']) for s in find_spikes(series, windows, 5.0)] == [('a', '5')]
    assert find_spikes(series, windows, 40.0) == []                  # with that much noise the same rise is not evidence
