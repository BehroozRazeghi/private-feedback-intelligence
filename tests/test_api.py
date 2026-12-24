import io
import json
import random

import pytest

pytest.importorskip('fastapi')
pytest.importorskip('httpx')
pytest.importorskip('multipart')
from fastapi.testclient import TestClient      # noqa: E402

from private_feedback_intelligence.api import create_app      # noqa: E402

SETTINGS = {'taxonomy': 'product', 'classifier': 'keyword', 'start': '2026-01-05', 'end': '2026-03-01', 'window': 'week', 'epsilon': 1.0, 'cap': 3, 'exclude': ['other']}
PRIVATE_KEYS = ('users_limited_by_cap', 'user_cells', 'share_of_user_cells_kept', 'records_outside_the_windows', 'max_records_from_one_user')


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv('PFI_API_KEYS', raising=False)
    return TestClient(create_app(str(tmp_path), budget=2.0, rng=random.Random(11), seed='fixed for the tests'))


def test_page_health_and_config(client):
    assert client.get('/health').json()['status'] == 'ok'
    page = client.get('/').text
    assert 'Curator side' in page and 'privacy boundary' in page
    cfg = client.get('/api/config').json()
    assert cfg['classifiers'] == ['keyword', 'labels'] and set(cfg['taxonomies']) == {'product', 'airline'} and cfg['budget_per_dataset'] == 2.0


def test_plan_reads_no_data(client):
    p = client.post('/api/plan', json={'epsilon': 1, 'cap': 3, 'windows': 8}).json()
    assert p['interval_95'] == 9 and p['cells_in_a_theme_total'] == 8 and p['total_interval_95'] == 23
    wider = client.post('/api/plan', json={'epsilon': 0.5, 'cap': 3, 'windows': 8}).json()
    assert wider['noise_std'] > 1.9 * p['noise_std']
    assert client.post('/api/plan', json={'epsilon': 0, 'cap': 3}).status_code == 422


def test_release_flow_budget_and_refusal(client, tmp_path):
    ds = client.post('/api/datasets/demo').json()
    assert ds['synthetic'] and ds['curator_only']['users'] == 1500 and ds['budget']['remaining'] == 2.0
    r = client.post(f'/api/datasets/{ds["id"]}/releases', json=SETTINGS)
    assert r.status_code == 200, r.text
    body = r.json()
    names = [t['name'] for t in body['view']['themes']]
    assert 'Other' not in names and len(names) == 7 and set(names[:2]) == {'Feature requests', 'Reliability'}
    assert [(x['theme'], x['window']) for x in body['view']['rises']] == [('reliability', '2026-02-09')]      # the rise planted in the demo data
    assert body['budget']['spent'] == 1.0 and body['curator_only']['users'] == 1500
    assert client.post(f'/api/datasets/{ds["id"]}/releases', json=SETTINGS).status_code == 200
    refused = client.post(f'/api/datasets/{ds["id"]}/releases', json={**SETTINGS, 'epsilon': 0.1})
    assert refused.status_code == 409 and 'Nothing was released' in refused.json()['detail']
    budget = client.get(f'/api/datasets/{ds["id"]}/budget').json()
    assert budget['releases'] == 2 and budget['remaining'] == 0 and len(budget['entries']) == 2
    ledger = json.loads(next((tmp_path / 'ledgers').glob('demo-*.json')).read_text())       # parameters only on disk
    assert set(ledger) == {'dataset', 'epsilon_total', 'delta', 'entries'} and set(ledger['entries'][0]) == {'time', 'mechanism', 'epsilon', 'rho', 'cap', 'note'}


def test_what_leaves_the_server_holds_no_diagnostics(client):
    ds = client.post('/api/datasets/demo').json()
    body = client.post(f'/api/datasets/{ds["id"]}/releases', json={**SETTINGS, 'segments': ['free', 'team', 'enterprise']}).json()
    public = json.dumps(body['release']) + json.dumps(body['view'])
    assert not any(k in public for k in PRIVATE_KEYS)
    shared = client.get(f'/api/releases/{body["id"]}')
    assert shared.json() == body['release'] and len(shared.json()['cells']) == 8 * 8 * 3
    report = client.get(f'/api/releases/{body["id"]}/report.html').text
    assert 'user-level differential privacy, epsilon 1' in report and not any(k in report for k in PRIVATE_KEYS) and 'example.com' not in report
    assert set(body['view']['segments']) == {'free', 'team', 'enterprise'}


def test_upload_and_errors(client, demo_csv):
    data = open(demo_csv, 'rb').read()
    up = client.post('/api/datasets', files={'file': ('feedback.csv', io.BytesIO(data), 'text/csv')}, data={'name': 'Beta customers', 'segment_col': 'plan', 'label_col': 'theme'})
    assert up.status_code == 200, up.text
    ds = up.json()
    assert ds['name'] == 'Beta customers' and ds['curator_only']['users'] == 400 and ds['curator_only']['has_labels'] and not ds['synthetic']
    r = client.post(f'/api/datasets/{ds["id"]}/releases', json={**SETTINGS, 'classifier': 'labels', 'mechanism': 'gaussian'})
    assert r.status_code == 200 and r.json()['release']['noise']['mechanism'] == 'discrete gaussian' and r.json()['budget']['dataset'] == 'beta-customers'
    assert client.post('/api/datasets', files={'file': ('f.csv', io.BytesIO(data), 'text/csv')}, data={'user_col': 'customer'}).status_code == 400
    assert client.post('/api/datasets', files={'file': ('f.csv', io.BytesIO(b'user,time,text\n'), 'text/csv')}).status_code == 400
    assert client.post(f'/api/datasets/{ds["id"]}/releases', json={**SETTINGS, 'classifier': 'llm'}).status_code == 400
    assert client.post(f'/api/datasets/{ds["id"]}/releases', json={**SETTINGS, 'end': '2026-01-06'}).status_code == 400      # one window is not a trend
    assert client.post('/api/datasets/nope/releases', json=SETTINGS).status_code == 404
    assert client.get('/api/releases/nope').status_code == 404


def test_the_same_population_shares_one_ledger_across_uploads(client, demo_csv):
    data = open(demo_csv, 'rb').read()
    first = client.post('/api/datasets', files={'file': ('a.csv', io.BytesIO(data), 'text/csv')}, data={'name': 'customers'}).json()
    client.post(f'/api/datasets/{first["id"]}/releases', json={**SETTINGS, 'epsilon': 1.5})
    second = client.post('/api/datasets', files={'file': ('b.csv', io.BytesIO(data), 'text/csv')}, data={'name': 'Customers'}).json()
    assert second['budget']['spent'] == 1.5                           # uploading again does not reset the budget
    assert client.post(f'/api/datasets/{second["id"]}/releases', json=SETTINGS).status_code == 409


def test_api_keys(tmp_path, monkeypatch):
    monkeypatch.setenv('PFI_API_KEYS', 'k1, k2')
    c = TestClient(create_app(str(tmp_path)))
    assert c.get('/health').status_code == 200 and c.get('/api/config').status_code == 401
    assert c.post('/api/datasets/demo', headers={'Authorization': 'Bearer nope'}).status_code == 401
    assert c.get('/api/config', headers={'Authorization': 'Bearer k2'}).status_code == 200
