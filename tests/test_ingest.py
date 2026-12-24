import csv

import pytest

from private_feedback_intelligence.ingest import contribution_profile, pseudonym, read_feedback, redact, window_of, windows_between, parse_time


def test_redaction():
    out = redact('Mail jane.doe@example.com or @jane_d, booking ABC123, card 4111111111111111, see https://x.example/y?id=5')
    for leak in ('jane.doe', '@jane_d', 'ABC123', '4111111111111111', 'x.example'):
        assert leak not in out
    assert redact('The app is slow since version 12') == 'The app is slow since version 12'


def test_pseudonyms_are_stable_keyed_and_case_insensitive():
    assert pseudonym('Jane@Example.com ', 'k1') == pseudonym('jane@example.com', 'k1')
    assert pseudonym('jane@example.com', 'k1') != pseudonym('jane@example.com', 'k2')
    assert 'jane' not in pseudonym('jane@example.com', 'k1') and len(pseudonym('x', 'k')) == 16


def test_windows():
    assert windows_between('2026-01-05', '2026-01-25', 'week') == ['2026-01-05', '2026-01-12', '2026-01-19']
    assert windows_between('2026-01-30', '2026-03-02', 'month') == ['2026-01', '2026-02', '2026-03']
    assert len(windows_between('2015-02-17', '2015-02-24', 'day')) == 8
    assert window_of(parse_time('2026-01-11 23:59:00'), 'week') == '2026-01-05'       # a Sunday belongs to the week of the Monday before
    assert window_of(parse_time('2015-02-24 11:35:52 -0800'), 'day') == '2015-02-24'
    with pytest.raises(ValueError):
        window_of(parse_time('2026-01-01'), 'year')


def write(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return str(path)


def test_read_feedback_counts_what_it_drops(tmp_path):
    rows = [{'id': '1', 'who': 'a@x.org', 'at': '2026-01-05', 'msg': 'slow, mail me at a@x.org', 'plan': 'free'},
            {'id': '1', 'who': 'a@x.org', 'at': '2026-01-05', 'msg': 'slow, mail me at a@x.org', 'plan': 'free'},
            {'id': '2', 'who': 'b@x.org', 'at': 'yesterday', 'msg': 'crash', 'plan': 'team'},
            {'id': '3', 'who': 'b@x.org', 'at': '2026-03-09', 'msg': 'crash', 'plan': 'team'},
            {'id': '4', 'who': '', 'at': '2026-01-06', 'msg': 'crash', 'plan': 'team'},
            {'id': '5', 'who': 'c@x.org', 'at': '2026-01-13', 'msg': 'crash', 'plan': ''}]
    path = write(tmp_path / 'f.csv', rows)
    records, dropped = read_feedback(path, 'key', user_col='who', time_col='at', text_col='msg', granularity='week', segment_col='plan', id_col='id',
                                     windows=windows_between('2026-01-05', '2026-01-18', 'week'))
    assert dropped == {'duplicate': 1, 'outside_windows': 1, 'empty': 1, 'bad_time': 1}
    assert [(r.window, r.segment) for r in records] == [('2026-01-05', 'free'), ('2026-01-12', None)]
    assert 'a@x.org' not in records[0].text and records[0].user == pseudonym('a@x.org', 'key')
    with pytest.raises(ValueError, match="column not found: 'user'"):
        read_feedback(path, 'key')


def test_contribution_profile(demo_csv):
    records, _ = read_feedback(demo_csv, 'key', granularity='week')
    p = contribution_profile(records)
    assert p['users'] == 400 and p['records'] == len(records) and p['median'] == 1 and p['max'] > 10
    assert 0 < p['share_of_records_from_top_1_percent_of_users'] < 0.5
