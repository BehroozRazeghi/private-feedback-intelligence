# Architecture

![From raw feedback to a table that can be shared](figures/pipeline.png)

The package is small on purpose. The privacy mechanism is two modules with no dependencies (`dp.py`,
`release.py`), so the part that has to be right can be read in one sitting. Everything else is input, output
and convenience.

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `dp.py` | Exact samplers for discrete Laplace and discrete Gaussian noise; calibration from epsilon, delta and the cap; noise ranges; the budget ledger | standard library |
| `release.py` | Distinct users per cell, the per-user cap, the released table and what is computed from it (totals, shares, ranking, rises) | `dp.py` |
| `ingest.py` | CSV rows to records: keyed pseudonyms, redaction, time windows, counts of dropped rows | standard library |
| `taxonomy.py` | Theme lists as JSON; two are bundled (`product`, `airline`) | standard library |
| `classify.py` | Three classifiers with one interface: keyword rules, TF-IDF + logistic regression, an OpenAI-compatible endpoint | scikit-learn or httpx, optional |
| `audit.py` | Lower bound on epsilon from repeated runs on neighbouring datasets | numpy |
| `report.py` | Text and HTML views of a release | `release.py` |
| `api.py`, `web/index.html` | HTTP API and a single-file web interface | FastAPI, optional |
| `cli.py` | The `pfi` command | all of the above |
| `demo.py` | A synthetic feedback file for trying the pipeline | standard library |

## Data flow

1. **Ingest.** `read_feedback` reads a CSV file into `Record(user, window, text, segment, label)`. The user id
   is replaced by `HMAC-SHA256(secret, id)` truncated to 16 hex characters. The text is redacted. Rows with an
   empty user or text, an unreadable time, a repeated id or a window outside the fixed list are dropped and
   counted.
2. **Classify.** A classifier maps each text to one theme id. All three classifiers are per-record functions:
   the label of one record never depends on another record. The language-model classifier sends one text per
   request for that reason, and a test checks it.
3. **Bound.** `bound_contributions` collects each user's set of cells and keeps at most `cap` of them, chosen
   with a per-user random generator seeded from a release seed and the pseudonym. The release seed comes from
   `secrets.token_hex` unless a test supplies one.
4. **Charge.** `Ledger.charge` adds the release to the budget file and raises `BudgetExceeded` if the total
   would pass the limit. This happens before step 5.
5. **Noise.** `Noise.sample` draws one integer per cell of the full grid from the exact sampler, using
   `random.SystemRandom`.
6. **Release.** `Release` holds the noisy grid and the public parameters. `to_dict` is the file format.
   `totals`, `shares`, `ranking`, `spikes` and `total_std` read only the grid.

`make_release` performs steps 3 to 6 and returns two things: the `Release`, and a dictionary of exact
diagnostics for the curator. Keeping them as separate return values is what lets every interface keep them
apart.

## The released table

```json
{
  "themes": ["performance", "reliability", "..."],
  "windows": ["2026-01-05", "2026-01-12", "..."],
  "segments": [null],
  "noise": {"mechanism": "discrete laplace", "epsilon": 1.0, "cap": 3, "noise_std": 4.223, "interval_95": 9, "scale": 3.0},
  "meta": {"privacy_unit": "user", "adjacency": "add or remove all feedback of one user",
           "statistic": "distinct users per theme, window and segment", "cells": 64, "cap": 3},
  "cells": [{"theme": "performance", "window": "2026-01-05", "segment": null, "count": 41}, "..."]
}
```

Counts are integers and can be negative: clamping at zero is left to the views, so that sums of cells stay
unbiased.

## Design decisions

- **No dependencies in the core.** A privacy mechanism that needs a numerical stack inherits its
  floating-point behaviour. `dp.py` and `release.py` use Python integers and `fractions.Fraction` only.
- **Epsilon is converted to an exact fraction from its decimal text.** `0.1` becomes 1/10, not the nearest
  binary double, so the Laplace scale is the number the caller wrote.
- **The Gaussian variance is rounded up.** Calibration never produces less noise than the target requires.
- **Noise ranges are computed from the distribution.** The 95% range next to a count is the smallest k with
  P(|noise| ≤ k) ≥ 0.95 for the actual discrete distribution, not a normal approximation.
- **The fast sampler is fenced off.** `fast_noise` draws from the same distributions with numpy for the
  accuracy benchmarks. It is never used for a release, and a test compares it with the exact samplers.
- **The web service keeps feedback in memory only.** An upload is parsed into pseudonym, timestamp, redacted
  text, segment and label, and the original bytes are discarded. The only files the service writes are
  ledgers.
- **Rises are a rule on the released table.** A window is a rise when it exceeds the median of the theme's
  other windows by more than three standard deviations (counting variation plus twice the noise variance) and
  by a factor of 1.5. The rule knows the noise level from the public parameters.

## What a different deployment would change

- A database instead of CSV files: replace `read_feedback`; `read_rows` takes any iterable of dictionaries.
- A different classifier: anything with `classify(texts) -> labels` that treats each text independently.
- Several curators: put the ledger in a store with transactions; the file-based ledger assumes one writer.
- Long-running weekly releases: see the note on budgets over time in [privacy.md](privacy.md#limits).
