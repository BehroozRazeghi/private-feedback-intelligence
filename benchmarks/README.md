# Benchmarks

Five scripts produce every number in the README and in `docs/`. Each writes one JSON file to `results/` with
aggregate figures only. Per-record output (classifier predictions) goes to `runs/`, which is git-ignored.

| Script | Writes | Time on a laptop | What it measures |
|---|---|---|---|
| `dataset_profile.py` | `results/dataset_profile.json` | seconds | How unevenly users contribute; what each cap keeps |
| `classification.py` | `results/classification.json`, `runs/predictions.json` | about half a minute | Keyword rules and the trained classifier against human labels |
| `utility.py` | `results/utility.json` | seconds | Error against epsilon, cap, number of users and segment size; sources of error; rises |
| `privacy_audit.py` | `results/privacy_audit.json` | about a minute | Empirical lower bound on epsilon for the release and for two incorrect designs |

`_common.py` loads the data and holds the fixed settings (windows, label mapping, theme list).

## Getting the data

The evaluation file is **Twitter US Airline Sentiment** (`Tweets.csv`, 14,640 rows, about 3.4 MB), published
by Crowdflower in its "Data for Everyone" collection and distributed on Kaggle as
`crowdflower/twitter-airline-sentiment` under CC BY-NC-SA 4.0. It is not included here.

1. Download `Tweets.csv` from the dataset's Kaggle page (a free account is needed), or with the Kaggle command
   line: `kaggle datasets download -d crowdflower/twitter-airline-sentiment --unzip`.
2. Put it outside the repository, or under `data/`, which is git-ignored.
3. Point the scripts at it:

```bash
export PFI_AIRLINE_CSV=/path/to/Tweets.csv
sha256sum "$PFI_AIRLINE_CSV"
# ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e
```

The scripts warn if the checksum differs from the file the published results were computed on.

The file contains real Twitter handles and tweet text. Keep it out of commits, issues and logs. The result
files contain neither.

## Running

```bash
pip install -e '.[bench,figures,test]'
python benchmarks/dataset_profile.py
python benchmarks/classification.py        # must run before utility.py: it writes the predictions utility.py reads
python benchmarks/utility.py
python benchmarks/privacy_audit.py
bash scripts/render_diagrams.sh            # redraws docs/figures from results/ (needs Graphviz for the diagrams)
```

`utility.py` is seeded, so its numbers reproduce exactly with the same file and library versions.
`privacy_audit.py` seeds the exact samplers and reproduces as well. If `runs/predictions.json` is missing,
`utility.py` skips the classifier rows of the error decomposition.

## Settings

- Windows: the eight days 2015-02-17 to 2015-02-24. User: the Twitter handle. Segment: the airline.
- Theme: the human-assigned negative reason, mapped to ten complaint themes; positive and neutral tweets are
  `not_a_complaint`.
- Default cap 4; Gaussian delta 1e-06; 400 releases per setting in `utility.py`; 100,000 releases per dataset
  in `privacy_audit.py`.
- Accuracy is always measured against exact distinct-user counts from the human labels, without cap or noise.

## Adding a dataset

A new dataset needs a loader like `load()` in `_common.py` that returns records and theme labels, a theme
list, and a fixed list of windows. The scripts take the rest from there. Check the licence of the data before
publishing results from it, and keep result files free of text and identifiers.
