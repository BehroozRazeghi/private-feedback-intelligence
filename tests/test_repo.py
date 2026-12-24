"""Checks on the repository itself: documents point at files that exist, numbers come from result files that hold
aggregates only, and nothing that looks like feedback data is present."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / 'README.md', *sorted((ROOT / 'docs').glob('*.md')), ROOT / 'benchmarks' / 'README.md', ROOT / 'SECURITY.md', ROOT / 'CONTRIBUTING.md', ROOT / 'CHANGELOG.md']
pytestmark = pytest.mark.skipif(not (ROOT / 'docs').is_dir(), reason='installed without the repository')


def test_links_and_images_resolve():
    for doc in DOCS:
        for target in re.findall(r'\]\(([^)#\s]+)(?:#[^)]*)?\)', doc.read_text()):
            if target.startswith(('http://', 'https://', 'mailto:')):
                continue
            assert (doc.parent / target).exists(), f'{doc.relative_to(ROOT)} links to missing {target}'


def test_every_figure_is_used_and_has_a_source():
    text = ''.join(d.read_text() for d in DOCS)
    for png in (ROOT / 'docs' / 'figures').glob('*.png'):
        assert png.name in text, f'{png.name} is not referenced by any document'
        assert png.with_suffix('.svg').exists() or png.name == 'web_interface.png'
    for dot in (ROOT / 'docs' / 'diagrams').glob('*.dot'):
        assert (ROOT / 'docs' / 'figures' / (dot.stem + '.png')).exists()


def test_version_is_consistent():
    from private_feedback_intelligence import __version__
    assert f'version = "{__version__}"' in (ROOT / 'pyproject.toml').read_text()
    assert f'## {__version__} ' in (ROOT / 'CHANGELOG.md').read_text()


def test_result_files_hold_aggregates_only():
    files = sorted((ROOT / 'results').glob('*.json'))
    assert {f.name for f in files} == {'dataset_profile.json', 'classification.json', 'utility.json', 'privacy_audit.json'}
    for f in files:
        text = f.read_text()
        data = json.loads(text)
        assert data['dataset_sha256'] and len(text) < 200_000
        assert '@' not in text and 'http' not in text, f'{f.name} contains something that looks like a handle or a link'
        for forbidden in ('"text"', '"tweet_id"', '"user"', '"handle"', '"predictions"'):
            assert forbidden not in text, f'{f.name} has a per-record field {forbidden}'


def test_no_feedback_data_in_the_repository():
    ignore = (ROOT / '.gitignore').read_text()
    for pattern in ('data/', '*.csv', 'runs/', '.env', '*.joblib', 'ledger*.json'):
        assert pattern in ignore
    stray = [p for p in ROOT.rglob('*.csv') if not {'data', 'runs', '.venv', 'venv', 'node_modules'} & set(p.relative_to(ROOT).parts)]
    assert not stray, f'CSV files outside data/: {stray}'


def test_documents_use_plain_punctuation():
    for doc in DOCS:
        text = doc.read_text()
        assert '\u2014' not in text and '\u2013' not in text, doc.name
