# SPDX-License-Identifier: Apache-2.0
"""HTTP API and web interface for the curator.

    POST /api/datasets                  upload a feedback CSV (kept in memory, never written to disk)
    POST /api/datasets/demo             load the synthetic demo file instead
    GET  /api/datasets/{id}             columns, date range and contribution profile   [curator only, not private]
    POST /api/plan                      what the noise will be for given settings; reads no data, costs nothing
    POST /api/datasets/{id}/releases    the private release; charged to the dataset's budget ledger
    GET  /api/datasets/{id}/budget      what the ledger has spent
    GET  /api/releases/{id}             a release as JSON (safe to share), or /report.html for a page
    GET  /api/config, /health

The server holds raw feedback and is meant to run inside the curator's network. Set PFI_API_KEYS to a
comma-separated list to require ``Authorization: Bearer <key>`` on every /api route.
"""
from __future__ import annotations

import csv
import io
import os
import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime
from importlib import resources
from pathlib import Path

try:
    from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel, Field
except ImportError as e:      # pragma: no cover
    raise RuntimeError('The API needs: pip install "private-feedback-intelligence[api]"') from e

from . import __version__
from .classify import KeywordClassifier, LLMClassifier, ModelClassifier
from .dp import GAUSSIAN, LAPLACE, BudgetExceeded, Ledger, Noise
from .ingest import Record, check_columns, parse_time, pseudonym, redact, window_of, windows_between
from .release import make_release
from .report import privacy_line, render_html
from .taxonomy import load_taxonomy

MAX_UPLOAD = 50 * 1024 * 1024
MAX_WINDOWS = 400


@dataclass
class Row:
    user: str                   # pseudonym
    when: datetime
    text: str                   # redacted
    segment: str | None
    label: str | None


@dataclass
class Dataset:
    id: str
    name: str
    rows: list[Row]
    dropped: dict
    columns: list[str]
    synthetic: bool = False
    labels: dict = field(default_factory=dict)        # classifier results, by (taxonomy, classifier)


class PlanRequest(BaseModel):
    epsilon: float = Field(gt=0, le=100)
    cap: int = Field(ge=1, le=1000)
    mechanism: str = LAPLACE
    delta: float = Field(default=1e-6, gt=0, lt=1)
    windows: int = Field(default=1, ge=1, le=MAX_WINDOWS)
    segments: int = Field(default=1, ge=1, le=100)


class ReleaseRequest(BaseModel):
    taxonomy: str = 'product'
    classifier: str = 'keyword'
    start: str
    end: str
    window: str = 'week'
    epsilon: float = Field(gt=0, le=100)
    cap: int = Field(default=3, ge=1, le=1000)
    mechanism: str = LAPLACE
    delta: float = Field(default=1e-6, gt=0, lt=1)
    segments: list[str] | None = None
    exclude: list[str] = []
    note: str = ''


def slug(name: str) -> str:
    return re.sub(r'[^a-z0-9]+', '-', name.lower()).strip('-')[:60] or 'dataset'


def to_rows(dicts, secret: str, user_col: str, time_col: str, text_col: str, segment_col: str | None, label_col: str | None, id_col: str | None) -> tuple[list[Row], dict]:
    rows, seen, dropped = [], set(), {'duplicate': 0, 'empty': 0, 'bad_time': 0}
    for d in dicts:
        if id_col:
            if d.get(id_col) in seen:
                dropped['duplicate'] += 1
                continue
            seen.add(d.get(id_col))
        text, user = (d.get(text_col) or '').strip(), (d.get(user_col) or '').strip()
        if not text or not user:
            dropped['empty'] += 1
            continue
        try:
            when = parse_time(d.get(time_col) or '').replace(tzinfo=None)
        except ValueError:
            dropped['bad_time'] += 1
            continue
        rows.append(Row(pseudonym(user, secret), when, redact(text), (d.get(segment_col) or '').strip() or None if segment_col else None,
                        (d.get(label_col) or '').strip() or None if label_col else None))
    return rows, dropped


def profile(ds: Dataset) -> dict:
    """Statistics of the raw data. Not private."""
    per_user: dict[str, int] = {}
    for r in ds.rows:
        per_user[r.user] = per_user.get(r.user, 0) + 1
    counts = sorted(per_user.values())
    n = len(counts)
    segments: dict[str, int] = {}
    for r in ds.rows:
        if r.segment:
            segments[r.segment] = segments.get(r.segment, 0) + 1
    hist = {str(k): sum(c == k for c in counts) for k in (1, 2, 3, 4, 5)}
    hist['6+'] = sum(c >= 6 for c in counts)
    return {'records': len(ds.rows), 'users': n, 'first': min(r.when for r in ds.rows).date().isoformat() if ds.rows else None,
            'last': max(r.when for r in ds.rows).date().isoformat() if ds.rows else None, 'max_records_from_one_user': counts[-1] if n else 0,
            'users_with_one_record': hist['1'], 'records_per_user': hist, 'rows_dropped': ds.dropped,
            'share_of_records_from_top_1_percent_of_users': round(sum(counts[-max(1, n // 100):]) / max(sum(counts), 1), 4),
            'segments': dict(sorted(segments.items(), key=lambda kv: -kv[1])[:20]), 'has_labels': any(r.label for r in ds.rows)}


def create_app(data_dir: str = 'data/server', budget: float = 3.0, rng=None, seed: str | None = None) -> FastAPI:
    """``rng`` and ``seed`` fix the noise and the cap selection. They exist for tests; leave them unset for real releases."""
    keys = {k.strip() for k in os.environ.get('PFI_API_KEYS', '').split(',') if k.strip()}
    secret = os.environ.get('PFI_SECRET') or secrets.token_hex(32)       # without a configured key, pseudonyms last as long as the process
    model_path, llm_url = os.environ.get('PFI_MODEL'), os.environ.get('PFI_LLM_URL')
    datasets: dict[str, Dataset] = {}
    releases: dict[str, dict] = {}
    ledgers = Path(data_dir) / 'ledgers'

    def auth(authorization: str | None = Header(default=None)):
        if keys and (not authorization or authorization.removeprefix('Bearer ').strip() not in keys):
            raise HTTPException(401, 'missing or invalid API key')

    app = FastAPI(title='private-feedback-intelligence', version=__version__)
    guard = [Depends(auth)]

    def dataset(dataset_id: str) -> Dataset:
        if dataset_id not in datasets:
            raise HTTPException(404, 'no such dataset; upload the file again (uploads are kept in memory only)')
        return datasets[dataset_id]

    def ledger_for(ds: Dataset) -> Ledger:
        return Ledger(ledgers / f'{slug(ds.name)}.json', budget, 1e-6, slug(ds.name))

    def describe(ds: Dataset) -> dict:
        return {'id': ds.id, 'name': ds.name, 'synthetic': ds.synthetic, 'columns': ds.columns, 'curator_only': profile(ds), 'budget': ledger_for(ds).summary()}

    @app.get('/', response_class=HTMLResponse, include_in_schema=False)
    def index():
        return resources.files('private_feedback_intelligence').joinpath('web/index.html').read_text(encoding='utf-8')

    @app.get('/health')
    def health():
        return {'status': 'ok', 'version': __version__}

    @app.get('/api/config', dependencies=guard)
    def config():
        classifiers = ['keyword', 'labels'] + (['model'] if model_path else []) + (['llm'] if llm_url else [])
        tax = {name: [{'id': t.id, 'name': t.name} for t in load_taxonomy(name).themes] for name in ('product', 'airline')}
        return {'version': __version__, 'budget_per_dataset': budget, 'classifiers': classifiers, 'taxonomies': tax, 'mechanisms': [LAPLACE, GAUSSIAN],
                'default_theme': {name: load_taxonomy(name).default for name in tax}}

    @app.post('/api/datasets', dependencies=guard)
    async def upload(file: UploadFile = File(...), name: str = Form(''), user_col: str = Form('user'), time_col: str = Form('time'), text_col: str = Form('text'),
                     segment_col: str = Form(''), label_col: str = Form(''), id_col: str = Form('')):
        raw = await file.read(MAX_UPLOAD + 1)
        if len(raw) > MAX_UPLOAD:
            raise HTTPException(413, 'the file is larger than 50 MB')
        try:
            reader = csv.DictReader(io.StringIO(raw.decode('utf-8-sig')))
            options = {'user_col': user_col, 'time_col': time_col, 'text_col': text_col, 'segment_col': segment_col or None, 'label_col': label_col or None, 'id_col': id_col or None}
            check_columns(reader.fieldnames or [], options)
            rows, dropped = to_rows(reader, secret, **options)
        except UnicodeDecodeError:
            raise HTTPException(400, 'the file is not UTF-8 text')
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not rows:
            raise HTTPException(400, f'no usable rows were found (dropped: {dropped})')
        ds = Dataset(secrets.token_hex(8), name.strip() or Path(file.filename or 'feedback').stem, rows, dropped, list(reader.fieldnames or []))
        datasets[ds.id] = ds
        return describe(ds)

    @app.post('/api/datasets/demo', dependencies=guard)
    def demo():
        from .demo import rows as demo_rows
        rows, dropped = to_rows(demo_rows(), secret, 'user', 'time', 'text', 'plan', 'theme', None)
        ds = Dataset(secrets.token_hex(8), f'demo-{secrets.token_hex(2)}', rows, dropped, ['user', 'time', 'text', 'plan', 'theme'], synthetic=True)
        datasets[ds.id] = ds
        return describe(ds)

    @app.get('/api/datasets/{dataset_id}', dependencies=guard)
    def get_dataset(dataset_id: str):
        return describe(dataset(dataset_id))

    @app.get('/api/datasets/{dataset_id}/budget', dependencies=guard)
    def get_budget(dataset_id: str):
        ledger = ledger_for(dataset(dataset_id))
        return {**ledger.summary(), 'entries': ledger.data['entries']}

    @app.post('/api/plan', dependencies=guard)
    def plan(req: PlanRequest):
        try:
            noise = Noise.calibrate(req.mechanism, req.epsilon, req.cap, req.delta)
        except ValueError as e:
            raise HTTPException(400, str(e))
        cells = req.windows * req.segments
        return {**noise.describe(), 'cells_in_a_theme_total': cells, 'total_std': round(noise.std * cells ** 0.5, 2), 'total_interval_95': round(1.96 * noise.std * cells ** 0.5)}

    def labels_for(ds: Dataset, req: ReleaseRequest, taxonomy) -> list[str]:
        key = (req.taxonomy, req.classifier)
        if key not in ds.labels:
            texts = [r.text for r in ds.rows]
            if req.classifier == 'keyword':
                out = KeywordClassifier(taxonomy).classify(texts)
            elif req.classifier == 'labels':
                if not any(r.label for r in ds.rows):
                    raise HTTPException(400, 'this dataset was uploaded without a label column')
                out = [r.label or taxonomy.default for r in ds.rows]
            elif req.classifier == 'model' and model_path:
                out = ModelClassifier.load(model_path).classify(texts)
            elif req.classifier == 'llm' and llm_url:
                out = LLMClassifier(taxonomy, llm_url, os.environ.get('PFI_LLM_MODEL', 'local'), os.environ.get('PFI_LLM_KEY')).classify(texts)
            else:
                raise HTTPException(400, f'classifier {req.classifier!r} is not available on this server')
            ds.labels[key] = [lab if lab in taxonomy.ids else taxonomy.default for lab in out]
        return ds.labels[key]

    @app.post('/api/datasets/{dataset_id}/releases', dependencies=guard)
    def release(dataset_id: str, req: ReleaseRequest):
        ds = dataset(dataset_id)
        try:
            taxonomy = load_taxonomy(req.taxonomy)
            windows = windows_between(req.start, req.end, req.window)
            noise = Noise.calibrate(req.mechanism, req.epsilon, req.cap, req.delta)
        except (ValueError, FileNotFoundError) as e:
            raise HTTPException(400, str(e))
        if not 2 <= len(windows) <= MAX_WINDOWS:
            raise HTTPException(400, f'the range gives {len(windows)} windows; choose between 2 and {MAX_WINDOWS}')
        labels = labels_for(ds, req, taxonomy)
        allowed = set(windows)
        pairs = [(Record(r.user, window_of(r.when, req.window), r.text, r.segment), lab) for r, lab in zip(ds.rows, labels)]
        outside = sum(p[0].window not in allowed for p in pairs)
        segments = [s for s in (req.segments or []) if s] or None
        try:
            rel, diag = make_release([p[0] for p in pairs], [p[1] for p in pairs], taxonomy.ids, windows, noise, segments, rng=rng, ledger=ledger_for(ds), seed=seed, note=req.note)
        except BudgetExceeded as e:
            raise HTTPException(409, f'Refused: {e}. Nothing was released.')
        exclude = tuple(t for t in req.exclude if t in taxonomy.ids)
        shares, half = rel.shares(exclude), round(1.96 * rel.total_std())
        view = {'windows': windows, 'privacy': privacy_line(rel), 'total_interval_95': half, 'cell_interval_95': rel.noise['interval_95'] if len(rel.segments) == 1 else round(1.96 * rel.noise['noise_std'] * len(rel.segments) ** 0.5),
                'themes': [{'id': t, 'name': taxonomy.title(t), 'total': v, 'share': round(shares[t], 4), 'series': rel.series(t)} for t, v in rel.ranking(exclude=exclude)],
                'rises': [{**s, 'name': taxonomy.title(s['theme'])} for s in rel.spikes(exclude=exclude)],
                'segments': {s: [{'id': t, 'name': taxonomy.title(t), 'total': v} for t, v in rel.ranking(s, exclude)] for s in (segments or [])},
                'segment_interval_95': round(1.96 * rel.total_std(None)) if segments else None}
        rid = secrets.token_hex(8)
        releases[rid] = {'release': rel, 'taxonomy': req.taxonomy, 'exclude': exclude, 'dataset': ds.name}
        return {'id': rid, 'release': rel.to_dict(), 'view': view, 'budget': ledger_for(ds).summary(),
                'curator_only': {**diag, 'records_outside_the_windows': outside, 'classifier': req.classifier}}

    @app.get('/api/releases/{release_id}', dependencies=guard)
    def get_release(release_id: str):
        if release_id not in releases:
            raise HTTPException(404, 'no such release')
        return releases[release_id]['release'].to_dict()

    @app.get('/api/releases/{release_id}/report.html', response_class=HTMLResponse, dependencies=guard)
    def get_report(release_id: str):
        if release_id not in releases:
            raise HTTPException(404, 'no such release')
        r = releases[release_id]
        return render_html(r['release'], load_taxonomy(r['taxonomy']), r['exclude'], f'Feedback themes: {r["dataset"]}')

    return app
