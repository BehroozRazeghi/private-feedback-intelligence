# Contributing

Thank you for looking. Issues and pull requests are welcome.

## Set-up

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[api,ml,test]'
pytest                                   # no network, data or key needed
pfi demo                                 # the whole pipeline on synthetic data
```

The benchmarks need the evaluation file; see `benchmarks/README.md`.

## Ground rules

- **A change to `dp.py` or `release.py` needs an argument and a test.** Say in the pull request why the
  guarantee still holds. If the change touches what one user can affect, extend the sensitivity test in
  `tests/test_release.py`; if it touches a sampler, extend the distribution tests in `tests/test_dp.py`.
- **Nothing exact crosses to the release side.** Anything computed from raw data that is not part of the noisy
  table belongs in the curator-only diagnostics. Tests check the release file and the public parts of API
  responses for diagnostic fields; add yours to those checks.
- **Classifiers label one record at a time.** A classifier whose output for one record depends on other
  records breaks the sensitivity argument.
- **Numbers in the README and `docs/` come from files in `results/`,** which are written by scripts in
  `benchmarks/`. If a change moves a number, rerun the script and commit the new result file with it.
- **No feedback data in the repository.** Not the evaluation file, not samples of it, not screenshots of real
  feedback, not trained models. Result files hold aggregates only.
- Plain language in documentation. Say what was measured and what was not.

## Style

Python 3.10 or newer, type hints, `pyflakes` clean, lines up to 150 characters. The core (`dp.py`,
`release.py`, `ingest.py`, `taxonomy.py`) stays free of third-party imports.
