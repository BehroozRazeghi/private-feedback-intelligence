# Update report: 0.8.0 to 1.0.0

## Summary

Version 0.8.0 was a development candidate of about two hundred lines: a keyword taxonomy, a global per-user
cap, an exact discrete Laplace sampler, an LSA matcher, and experiments on software changelogs with weak
labels. Its handover named the open item: real timestamped feedback and classification measured against it.

Version 1.0.0 is a rewrite into a usable product with an evaluation on real feedback. The mechanism was kept
in spirit and rebuilt; everything around it is new.

## What was kept

- The privacy model: stable user identity, a fixed public theme list and window list, one cap across the whole
  grid, add-or-remove adjacency at user level, no private topic discovery.
- Exact integer noise from operating-system randomness.
- The package name and the Apache-2.0 licence.

## What changed, and why

| Area | 0.8.0 | 1.0.0 | Reason |
|---|---|---|---|
| Statistic | Users per theme | Distinct users per theme × window × segment cell | Trends and segments are what a team reads |
| Cap selection | First cells in alphabetical order | Random subset, seed independent of the data | Removes the bias towards early themes without weakening the bound |
| Noise | Discrete Laplace by integer ratio | Discrete Laplace by epsilon; discrete Gaussian with zCDP | Usable parameters; an option for wide releases |
| Accounting | None; API refused private releases | Ledger that composes and refuses | A per-release guarantee needs a sum |
| Classification | Keyword match, LSA matcher | Keyword rules, trained TF-IDF model, language-model client | Measurable against human labels |
| Evidence | 5,435 changelog bullets, weak labels | 14,481 tweets, 7,699 users, human labels | Real users, timestamps and text |
| Privacy testing | Unit tests of the sampler | Sensitivity test on random data; attack-based audit on real data | The claim itself is tested |
| Product | Two module entry points, a minimal API | `pfi` command, HTTP API, web interface, reports | Something a curator can use |

## Mathematical assumptions

Unchanged in kind, restated in `docs/privacy.md`: user-level add-or-remove adjacency; L1 sensitivity `cap` and
L2 sensitivity sqrt(cap) for the count vector; per-record classifiers; public, data-independent grid. New: the
cap selection uses per-release randomness that must be independent of the data; Gaussian releases are
accounted in zCDP and converted at the ledger's delta.

## Evidence

All fresh, from this release, on the file with SHA-256 `ea94b23f41892b29…`:

- `results/dataset_profile.json`: 7,699 users, 14,481 records, widest user footprint 18 cells.
- `results/classification.json`: accuracy 0.535 (keyword rules) and 0.617 (trained, out of fold by user).
- `results/utility.json`: error per cell 5.1 users at epsilon 1 and cap 4; best cap 4.
- `results/privacy_audit.json`: lower bound 0.93 for a claimed epsilon of 1; 6.8 and 9.0 for two incorrect
  designs.

The 0.8.0 changelog experiments are not carried over and nothing in this release depends on them.

## Tests

57 tests pass in the development environment (Python 3.13) and from a clean install of the release archive on
Python 3.11 and 3.12. They need no network, data or key. See the release notes for the exact commands.

## Not verified in this release

- The language-model classifier against a live model.
- The container image built and run (CI does this on GitHub).
- Any dataset other than the airline tweets.

## Dependencies and consumers

The core has no dependencies. Optional extras: scikit-learn and joblib (`ml`), httpx (`llm`), FastAPI, uvicorn
and python-multipart (`api`). Nothing else depends on this package.
