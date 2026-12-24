# SPDX-License-Identifier: Apache-2.0
"""Command line: ``pfi <command>``.

    demo       generate a synthetic feedback file and run the whole pipeline on it
    plan       what the noise will be for given settings; reads no data and costs nothing
    profile    how unevenly users contribute (curator only: not private)
    classify   assign a theme to every row of a feedback file
    train      fit the TF-IDF classifier on labelled feedback you may learn from
    release    the private release: noisy theme-by-window counts, charged to a budget ledger
    report     a text or HTML report from a release file
    budget     what a ledger has spent
    serve      web interface and HTTP API
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

from . import __version__
from .classify import KeywordClassifier, LLMClassifier, ModelClassifier
from .dp import GAUSSIAN, LAPLACE, BudgetExceeded, Ledger, Noise
from .ingest import contribution_profile, read_feedback, windows_between
from .release import Release, make_release
from .report import render_html, render_text
from .taxonomy import load_taxonomy


def secret() -> str:
    s = os.environ.get('PFI_SECRET')
    if not s:
        print('note: PFI_SECRET is not set; user pseudonyms use a default key. Set it to a private random value for real data.', file=sys.stderr)
    return s or 'unset-secret'


def classifier_for(a, taxonomy):
    if a.classifier == 'keyword':
        return KeywordClassifier(taxonomy)
    if a.classifier == 'model':
        if not a.model:
            sys.exit('--classifier model needs --model PATH (a file written by `pfi train`)')
        return ModelClassifier.load(a.model)
    return LLMClassifier(taxonomy, os.environ.get('PFI_LLM_URL', 'http://127.0.0.1:8080/v1'), a.llm_model or 'local', os.environ.get('PFI_LLM_KEY'))


def load(a, windows=None):
    return read_feedback(a.file, secret(), user_col=a.user_col, time_col=a.time_col, text_col=a.text_col, granularity=a.window, windows=windows,
                         segment_col=a.segment_col, label_col=a.label_col, id_col=a.id_col)


def run_release(a, records, taxonomy, windows) -> tuple[Release, dict]:
    labels = [r.label for r in records] if a.classifier == 'labels' else classifier_for(a, taxonomy).classify([r.text for r in records])
    labels = [lab if lab in taxonomy.ids else taxonomy.default for lab in labels]
    noise = Noise.calibrate(a.mechanism, a.epsilon, a.cap, a.delta)
    ledger = Ledger(a.ledger, a.budget, a.delta if a.mechanism == GAUSSIAN else 1e-6, a.dataset or Path(a.file).stem) if a.ledger else None
    segments = [s.strip() for s in a.segments.split(',')] if a.segments else None
    return make_release(records, labels, taxonomy.ids, windows, noise, segments, ledger=ledger, note=a.note or '')


def cmd_release(a) -> int:
    taxonomy = load_taxonomy(a.taxonomy)
    windows = windows_between(a.start, a.end, a.window)
    records, dropped = load(a, windows)
    try:
        release, diag = run_release(a, records, taxonomy, windows)
    except BudgetExceeded as e:
        print(f'refused: {e}', file=sys.stderr)
        return 3
    if a.out:
        Path(a.out).write_text(json.dumps(release.to_dict(), indent=1) + '\n')
    print(render_text(release, taxonomy, tuple(a.exclude.split(',')) if a.exclude else ()))
    print(f'\n[curator only, not private] {diag["users"]} users, {diag["records"]} records read, {sum(dropped.values())} rows dropped {dropped}; '
          f'the cap kept {100 * diag["share_of_user_cells_kept"]:.1f}% of user-cells and limited {diag["users_limited_by_cap"]} users', file=sys.stderr)
    if a.ledger:
        s = Ledger(a.ledger).summary()
        print(f'[ledger] spent {s["spent"]:g} of {s["epsilon_total"]:g}; {s["remaining"]:g} remaining', file=sys.stderr)
    return 0


def cmd_demo(a) -> int:
    from .demo import demo_windows, generate
    path = generate(a.out_dir + '/feedback.csv')
    start, end = demo_windows()
    print(f'Synthetic feedback written to {path} (invented users and text).\n')
    args = argparse.Namespace(file=str(path), user_col='user', time_col='time', text_col='text', window='week', segment_col=None, label_col=None, id_col=None,
                              classifier='keyword', model=None, llm_model=None, mechanism=LAPLACE, epsilon=a.epsilon, cap=3, delta=1e-6, ledger=None, budget=None, dataset=None,
                              segments=None, note='demo', taxonomy='product', start=start, end=end, out=a.out_dir + '/release.json', exclude='other')
    return cmd_release(args)


def cmd_plan(a) -> int:
    noise = Noise.calibrate(a.mechanism, a.epsilon, a.cap, a.delta)
    cells = a.windows * a.segments
    d = noise.describe()
    print(f'{d["mechanism"]}, epsilon {a.epsilon:g}' + (f', delta {a.delta:g}' if a.mechanism == GAUSSIAN else '') + f', each user in at most {a.cap} cells')
    print(f'  one cell:      noise standard deviation {d["noise_std"]:.1f}; 95% of cells within ±{d["interval_95"]} of the capped count')
    print(f'  a theme total: over {cells} cells ({a.windows} windows x {a.segments} segments), about ±{round(1.96 * noise.std * cells ** 0.5)} (95%)')
    print('  a count smaller than its range cannot be told apart from zero')
    return 0


def cmd_profile(a) -> int:
    records, dropped = load(a)
    print('Curator only. These are statistics of the raw data and are not private.')
    print(json.dumps({**contribution_profile(records), 'rows_dropped': dropped, 'windows_seen': len({r.window for r in records})}, indent=1))
    return 0


def cmd_classify(a) -> int:
    taxonomy = load_taxonomy(a.taxonomy)
    rows = list(csv.DictReader(open(a.file, newline='', encoding='utf-8')))
    from .ingest import redact
    labels = classifier_for(a, taxonomy).classify([redact(r[a.text_col]) for r in rows])
    with open(a.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) + ['theme'])
        w.writeheader()
        w.writerows({**r, 'theme': lab} for r, lab in zip(rows, labels))
    print(f'wrote {a.out}: {len(rows)} rows, {len(set(labels))} themes used')
    return 0


def cmd_train(a) -> int:
    taxonomy = load_taxonomy(a.taxonomy)
    rows = list(csv.DictReader(open(a.file, newline='', encoding='utf-8')))
    from .ingest import redact
    ModelClassifier(taxonomy).fit([redact(r[a.text_col]) for r in rows], [r[a.label_col] for r in rows]).save(a.out)
    print(f'trained on {len(rows)} labelled rows, wrote {a.out}. Use it only on feedback other than these rows.')
    return 0


def cmd_report(a) -> int:
    release, taxonomy = Release.from_dict(json.loads(Path(a.release).read_text())), load_taxonomy(a.taxonomy)
    exclude = tuple(a.exclude.split(',')) if a.exclude else ()
    if a.html:
        Path(a.html).write_text(render_html(release, taxonomy, exclude))
        print(f'wrote {a.html}')
    else:
        print(render_text(release, taxonomy, exclude))
    return 0


def cmd_budget(a) -> int:
    ledger = Ledger(a.ledger)
    print(json.dumps(ledger.summary(), indent=1))
    for e in ledger.data['entries']:
        print(f'  {e["time"]}  {e["mechanism"]:<8} epsilon {e["epsilon"]:g}  cap {e["cap"]}  {e["note"]}')
    return 0


def cmd_serve(a) -> int:
    try:
        import uvicorn

        from .api import create_app
    except ImportError:
        print('The server needs: pip install "private-feedback-intelligence[api]"', file=sys.stderr)
        return 2
    uvicorn.run(create_app(a.data_dir, a.budget), host=a.host, port=int(os.environ.get('PORT', a.port)), log_level='warning')
    return 0


def main(argv: list[str] | None = None) -> int:
    cols = argparse.ArgumentParser(add_help=False)
    cols.add_argument('file', help='CSV file with one row per piece of feedback')
    cols.add_argument('--user-col', default='user')
    cols.add_argument('--time-col', default='time')
    cols.add_argument('--text-col', default='text')
    cols.add_argument('--segment-col')
    cols.add_argument('--label-col', help='column with a theme id per row (use with --classifier labels)')
    cols.add_argument('--id-col', help='column with a unique id per row; repeated ids are read once')
    cols.add_argument('--window', default='week', choices=['day', 'week', 'month'])
    cls = argparse.ArgumentParser(add_help=False)
    cls.add_argument('--taxonomy', default='product', help='airline, product, or a JSON file')
    cls.add_argument('--classifier', default='keyword', choices=['keyword', 'model', 'llm', 'labels'])
    cls.add_argument('--model', help='classifier file from `pfi train`')
    cls.add_argument('--llm-model', help='model name at PFI_LLM_URL (an OpenAI-compatible endpoint)')
    p = argparse.ArgumentParser(prog='pfi', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--version', action='version', version=__version__)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('demo', help='synthetic data, whole pipeline')
    s.add_argument('--out-dir', default='data/demo')
    s.add_argument('--epsilon', type=float, default=1.0)
    s.set_defaults(fn=cmd_demo)
    s = sub.add_parser('plan', help='noise for given settings, without data')
    s.add_argument('--epsilon', type=float, required=True)
    s.add_argument('--cap', type=int, default=3)
    s.add_argument('--mechanism', default=LAPLACE, choices=[LAPLACE, GAUSSIAN])
    s.add_argument('--delta', type=float, default=1e-6)
    s.add_argument('--windows', type=int, default=1, help='number of time windows in the release')
    s.add_argument('--segments', type=int, default=1)
    s.set_defaults(fn=cmd_plan)
    sub.add_parser('profile', parents=[cols], help='contribution statistics (not private)').set_defaults(fn=cmd_profile)
    s = sub.add_parser('classify', parents=[cols, cls], help='label every row with a theme')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_classify)
    s = sub.add_parser('train', parents=[cols, cls], help='fit the TF-IDF classifier')
    s.add_argument('--out', required=True)
    s.set_defaults(fn=cmd_train)
    s = sub.add_parser('release', parents=[cols, cls], help='the private release')
    s.add_argument('--start', required=True, help='first day of the first window (fixed in advance, not read from the data)')
    s.add_argument('--end', required=True)
    s.add_argument('--epsilon', type=float, required=True)
    s.add_argument('--cap', type=int, default=3, help='most cells (theme x window x segment) one user may count in')
    s.add_argument('--mechanism', default=LAPLACE, choices=[LAPLACE, GAUSSIAN])
    s.add_argument('--delta', type=float, default=1e-6, help='for the gaussian mechanism')
    s.add_argument('--segments', help='comma-separated segment values (fixed in advance), with --segment-col')
    s.add_argument('--ledger', help='budget ledger file; the release is refused when it would exceed the budget')
    s.add_argument('--budget', type=float, help='total epsilon for a new ledger')
    s.add_argument('--dataset', help='name of the user population the ledger belongs to (default: the file name without extension)')
    s.add_argument('--note')
    s.add_argument('--exclude', help='theme ids to leave out of the printed ranking')
    s.add_argument('--out', help='write the release as JSON')
    s.set_defaults(fn=cmd_release)
    s = sub.add_parser('report', help='report from a release file')
    s.add_argument('release')
    s.add_argument('--taxonomy', default='product')
    s.add_argument('--exclude')
    s.add_argument('--html')
    s.set_defaults(fn=cmd_report)
    s = sub.add_parser('budget', help='show a ledger')
    s.add_argument('ledger')
    s.set_defaults(fn=cmd_budget)
    s = sub.add_parser('serve', help='web interface and API')
    s.add_argument('--host', default='127.0.0.1')
    s.add_argument('--port', type=int, default=8000)
    s.add_argument('--data-dir', default='data/server', help='where ledgers are kept')
    s.add_argument('--budget', type=float, default=3.0, help='total epsilon per uploaded dataset')
    s.set_defaults(fn=cmd_serve)
    a = p.parse_args(argv)
    try:
        return a.fn(a)
    except (ValueError, RuntimeError, FileNotFoundError, KeyError) as e:
        print(f'error: {e}', file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
