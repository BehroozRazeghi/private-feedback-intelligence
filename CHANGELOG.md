# Changelog

## 1.0.0 (2026-12-24)

First public release. Rewritten from the 0.8.0 development version.

### Added

- Released statistic: distinct users per theme, time window and segment, with one cap on each user's cells
  across the whole grid and random selection of the kept cells.
- Exact discrete Laplace sampler parameterised by epsilon, and an exact discrete Gaussian sampler with
  zero-concentrated accounting; noise ranges computed from the discrete distributions.
- Budget ledger that composes releases and refuses one that would exceed the budget, before noise is drawn.
- Ingestion with keyed pseudonyms, redaction, day, week and month windows, and counts of dropped rows.
- Three classifiers behind one interface: keyword rules, TF-IDF with logistic regression, and an
  OpenAI-compatible endpoint called one record at a time. Two bundled theme lists and support for custom ones.
- Post-processing on the released table: totals, shares, ranking, and a rule for rises that accounts for the
  noise.
- `pfi` command: `demo`, `plan`, `profile`, `classify`, `train`, `release`, `report`, `budget`, `serve`.
- HTTP API and a single-page web interface that separates curator-only diagnostics from what may be shared.
- Empirical privacy audit: a lower bound on epsilon from a distinguishing attack on neighbouring datasets.
- Evaluation on real public feedback (14,481 airline tweets from 7,699 users): contribution profile,
  classifier accuracy, error against epsilon, cap, population and segment size, sources of error, detection of
  rises, and the audit.
- 57 tests, CI on Python 3.10 and 3.12, a container image, charts and diagrams generated from result files.

### Changed from 0.8.0

- Counts are per user and cell over a theme × window × segment grid, not per user and theme.
- A user over the cap keeps a random subset of cells instead of the alphabetically first ones.
- The noise parameter is epsilon instead of a ratio of integers.
- The HTTP API can make private releases, because a ledger now exists.

### Removed

- The LSA "semantic" matcher, the exploratory clustering and the changelog-based experiments of 0.8.0. They
  were evaluated on weak labels from software changelogs, not on customer feedback, and are replaced by
  classifiers scored against human labels.
