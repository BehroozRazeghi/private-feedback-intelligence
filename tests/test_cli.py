import json

import pytest

from private_feedback_intelligence.cli import main

RANGE = ['--start', '2026-01-05', '--end', '2026-03-01']


def test_demo(tmp_path, capsys):
    assert main(['demo', '--out-dir', str(tmp_path)]) == 0
    out, err = capsys.readouterr()
    assert 'Synthetic feedback' in out and 'user-level differential privacy, epsilon 1' in out and 'Rise: Reliability in 2026-02-09' in out
    assert '[curator only, not private]' in err and '[curator only' not in out            # diagnostics go to stderr, the release to stdout
    release = json.loads((tmp_path / 'release.json').read_text())
    assert len(release['cells']) == 8 * 8 and 'users' not in json.dumps(release['meta']).replace('distinct users', '')


def test_release_with_ledger_and_refusal(tmp_path, demo_csv, capsys, monkeypatch):
    monkeypatch.setenv('PFI_SECRET', 'k')
    ledger = str(tmp_path / 'ledger.json')
    base = ['release', demo_csv, *RANGE, '--cap', '3', '--ledger', ledger, '--budget', '1.5', '--segment-col', 'plan', '--segments', 'free,team', '--exclude', 'other']
    assert main([*base, '--epsilon', '1', '--out', str(tmp_path / 'r.json'), '--note', 'first']) == 0
    assert main([*base, '--epsilon', '1']) == 3
    out, err = capsys.readouterr()
    assert 'refused' in err and 'budget is 1.5' in err
    assert main(['budget', ledger]) == 0
    assert '"spent": 1.0' in capsys.readouterr().out
    assert main(['report', str(tmp_path / 'r.json'), '--html', str(tmp_path / 'r.html'), '--exclude', 'other']) == 0
    html = (tmp_path / 'r.html').read_text()
    assert '<svg' in html and 'Reliability' in html and 'example.com' not in html
    assert main(['report', str(tmp_path / 'r.json')]) == 0 and 'theme' in capsys.readouterr().out


def test_profile_and_errors(demo_csv, capsys):
    assert main(['profile', demo_csv]) == 0
    out = capsys.readouterr().out
    assert 'not private' in out and '"users": 400' in out
    assert main(['profile', demo_csv, '--user-col', 'customer']) == 2
    assert 'column not found' in capsys.readouterr().err
    assert main(['release', demo_csv, *RANGE, '--epsilon', '0']) == 2


def test_train_classify_release_with_a_model(tmp_path, demo_csv, capsys):
    pytest.importorskip('sklearn')
    model = str(tmp_path / 'm.joblib')
    assert main(['train', demo_csv, '--label-col', 'theme', '--out', model]) == 0
    assert main(['classify', demo_csv, '--classifier', 'model', '--model', model, '--out', str(tmp_path / 'labelled.csv')]) == 0
    assert (tmp_path / 'labelled.csv').read_text().splitlines()[0].endswith(',theme')
    assert main(['release', demo_csv, *RANGE, '--epsilon', '1', '--classifier', 'model', '--model', model]) == 0
    assert 'Feature requests' in capsys.readouterr().out


def test_plan_reads_no_data(capsys):
    assert main(['plan', '--epsilon', '1', '--cap', '3', '--windows', '8']) == 0
    out = capsys.readouterr().out
    assert 'within ±9 of the capped count' in out and 'about ±23' in out
    assert main(['plan', '--epsilon', '1', '--cap', '4', '--mechanism', 'gaussian']) == 0
    assert 'delta 1e-06' in capsys.readouterr().out and main(['plan', '--epsilon', '-1']) == 2
