# Interfaces

Three ways to use the same pipeline: the `pfi` command, the HTTP API, and the Python package.

## Input file

A CSV file with one row per piece of feedback, UTF-8, with a header row.

| Column | Required | Default name | Notes |
|---|---|---|---|
| user | yes | `user` | Any stable id. Replaced by a keyed pseudonym on reading. |
| time | yes | `time` | `2026-01-05`, `2026-01-05 14:03:00`, `2026-01-05T14:03:00+01:00`, `01/05/2026` |
| text | yes | `text` | Free text. E-mail addresses, handles, links and long numbers are removed. |
| segment | no | none | A category such as plan or region. Segment values to release are listed explicitly. |
| label | no | none | A theme id per row, for feedback that is already tagged or for training. |
| id | no | none | A unique row id; repeated ids are read once. |

## Command line

```text
pfi demo       [--out-dir DIR] [--epsilon E]
pfi plan       --epsilon E [--cap N] [--mechanism laplace|gaussian] [--delta D] [--windows N] [--segments N]
pfi profile    FILE [column options]
pfi classify   FILE --out LABELLED.csv [--taxonomy T] [--classifier keyword|model|llm] [--model PATH]
pfi train      FILE --label-col COLUMN --out MODEL.joblib [--taxonomy T]
pfi release    FILE --start DAY --end DAY --epsilon E [--cap N] [--window day|week|month]
               [--taxonomy T] [--classifier keyword|model|llm|labels] [--model PATH]
               [--mechanism laplace|gaussian] [--delta D]
               [--segment-col COLUMN --segments A,B,C]
               [--ledger LEDGER.json [--budget TOTAL] [--dataset NAME]] [--note TEXT]
               [--exclude THEME,THEME] [--out RELEASE.json]
pfi report     RELEASE.json [--taxonomy T] [--exclude THEME] [--html REPORT.html]
pfi budget     LEDGER.json
pfi serve      [--host H] [--port P] [--data-dir DIR] [--budget TOTAL]
```

Column options for every command that reads a file: `--user-col`, `--time-col`, `--text-col`, `--segment-col`,
`--label-col`, `--id-col`.

- `pfi release` prints the report on standard output and the curator-only diagnostics on standard error, so
  redirecting standard output gives something that can be shared.
- Exit codes: 0 success, 2 bad input, 3 release refused by the ledger.
- `--taxonomy` takes `product`, `airline` or the path of a JSON file with the same shape as
  `examples/shop_taxonomy.json`.
- `--ledger` creates the ledger on first use (then `--budget` is required) and charges it afterwards. Without
  `--ledger` nothing is recorded, which is only appropriate for experiments.

Environment variables: `PFI_SECRET` (key for pseudonyms), `PFI_LLM_URL`, `PFI_LLM_KEY` (language-model
classifier), `PORT` (overrides `--port` for `pfi serve`).

## HTTP API

Start with `pfi serve`. Interactive documentation is at `/docs`. All `/api` routes require `Authorization:
Bearer <key>` when `PFI_API_KEYS` is set.

| Method and path | Purpose | Private? |
|---|---|---|
| `GET /health` | Liveness and version | n/a |
| `GET /api/config` | Budget per dataset, classifiers and theme lists available | public parameters |
| `POST /api/plan` | Noise for given settings; reads no data | public parameters |
| `POST /api/datasets` | Upload a CSV file (multipart form) | response contains **curator-only** profile |
| `POST /api/datasets/demo` | Load the synthetic demo data | synthetic |
| `GET /api/datasets/{id}` | Columns, profile and budget of a loaded dataset | **curator only** |
| `POST /api/datasets/{id}/releases` | Make a release; charged to the ledger | see below |
| `GET /api/datasets/{id}/budget` | Ledger summary and entries | parameters only |
| `GET /api/releases/{id}` | The released table as JSON | safe to share |
| `GET /api/releases/{id}/report.html` | A report page made from the table | safe to share |

Upload:

```bash
curl -s -X POST http://127.0.0.1:8000/api/datasets \
  -F file=@feedback.csv -F name=customers -F user_col=customer_id -F time_col=created_at -F text_col=comment
```

Release:

```bash
curl -s -X POST http://127.0.0.1:8000/api/datasets/$ID/releases -H 'content-type: application/json' -d '{
  "taxonomy": "product", "classifier": "keyword", "window": "week",
  "start": "2026-01-05", "end": "2026-03-29", "epsilon": 1, "cap": 3, "exclude": ["other"]}'
```

The response has four parts, and the split is the point of the design:

```json
{
  "id": "…",
  "release": { "themes": [], "windows": [], "segments": [], "noise": {}, "meta": {}, "cells": [] },
  "view": { "themes": [], "rises": [], "privacy": "…", "total_interval_95": 23, "cell_interval_95": 9 },
  "budget": { "dataset": "customers", "epsilon_total": 3.0, "spent": 1.0, "remaining": 2.0, "releases": 1 },
  "curator_only": { "users": 0, "records": 0, "share_of_user_cells_kept": 0.0, "users_limited_by_cap": 0 }
}
```

`release` and `view` are computed from the noisy table and may be shared. `curator_only` is exact and may not.
`GET /api/releases/{id}` returns `release` alone.

Errors: 400 for bad input (a missing column, an unknown classifier, fewer than two windows), 404 for an
unknown dataset or release, 409 when the ledger refuses a release, 413 for an upload over 50 MB, 422 for a
body that fails validation.

The service keeps datasets and releases in memory and forgets them when it stops. Ledgers are files under
`--data-dir` and persist. A dataset uploaded again under the same name continues on the same ledger.

## Python

```python
from private_feedback_intelligence.classify import KeywordClassifier
from private_feedback_intelligence.dp import LAPLACE, Ledger, Noise
from private_feedback_intelligence.ingest import read_feedback, windows_between
from private_feedback_intelligence.release import make_release
from private_feedback_intelligence.taxonomy import load_taxonomy

taxonomy = load_taxonomy('product')
windows = windows_between('2026-01-05', '2026-03-29', 'week')
records, dropped = read_feedback('feedback.csv', secret=KEY, granularity='week', windows=windows)
labels = KeywordClassifier(taxonomy).classify([r.text for r in records])

noise = Noise.calibrate(LAPLACE, epsilon=1.0, cap=3)
ledger = Ledger('customers.ledger.json', epsilon_total=4.0, dataset='customers')
release, curator_only = make_release(records, labels, taxonomy.ids, windows, noise, ledger=ledger)

release.ranking()                 # [(theme, noisy total), ...]
release.series('reliability')     # noisy count per window
release.spikes()                  # rises, judged against the noise level
release.to_dict()                 # the shareable file
```

| Object | What it is |
|---|---|
| `Noise.calibrate(mechanism, epsilon, cap, delta=0)` | A calibrated noise distribution: `.sample(rng)`, `.std`, `.interval(0.95)`, `.describe()` |
| `Ledger(path, epsilon_total, delta, dataset)` | Budget file: `.charge(noise, note)`, `.spent()`, `.remaining`, `.summary()` |
| `make_release(records, labels, themes, windows, noise, segments, ledger=…)` | Returns `(Release, curator_only)` |
| `Release` | `.value`, `.series`, `.totals`, `.ranking`, `.shares`, `.spikes`, `.total_std`, `.to_dict`, `.from_dict` |
| `exact_counts(...)`, `contribution_profile(records)` | Exact, **not private**: for the curator and for evaluation |
| `epsilon_lower_bound(with_user, without_user, delta)` | The audit: a lower bound on epsilon from repeated runs |

A runnable version is in `examples/python_api.py`.
