# Private Feedback Intelligence

[![tests](https://github.com/BehroozRazeghi/private-feedback-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/BehroozRazeghi/private-feedback-intelligence/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-Apache--2.0-green)

Turn customer feedback into theme counts that can be shared outside the team that holds the raw text: how many
users raised each theme in each week, which themes are largest, and which are rising.

"Private" has a concrete meaning here. Each release satisfies user-level differential privacy: the released
table would be almost the same if any one user's entire feedback were removed, however much that user wrote.
"Almost" is set by one parameter, epsilon, and the tool keeps a budget of it and refuses a release that would
exceed the budget. The claim is tested by attacking the release on real data.

![From raw feedback to a table that can be shared](docs/figures/pipeline.png)

## Features

- **Ingestion** from a CSV file with a user, a time and a text per row, and optionally a segment. User ids
  become keyed pseudonyms (HMAC-SHA256); e-mail addresses, handles, links and long numbers are removed from
  the text.
- **Theme assignment** against a fixed, public theme list, with keyword rules, a trained TF-IDF classifier, or
  a language model on your own network. Two theme lists are bundled; your own is one JSON file.
- **Bounded contributions.** The statistic is the number of distinct users per theme, time window and segment.
  Each user counts in at most `cap` cells of the whole table, so one user can change at most `cap` counts by
  one.
- **Exact integer noise.** Discrete Laplace or discrete Gaussian noise is added to every cell, drawn with
  rejection samplers in integer arithmetic from operating-system randomness. No floating-point noise.
- **Budget ledger.** Releases from the same user population add up. A release is charged before any noise is
  drawn, and one that would exceed the budget is refused.
- **Reports from the released table only:** totals, shares, a ranking, rises, and the noise range next to
  every number. Exact diagnostics for choosing the cap are kept on the curator's side and marked as not for
  sharing.
- **Privacy audit.** A script runs the release 100,000 times with and without one user and measures how well
  the best possible test tells the two apart.
- **Three interfaces:** the `pfi` command, an HTTP API with a web page, and a Python package. The core has no
  third-party dependency. 57 tests run without a network, a data file or a key.

## Results

Everything below is measured on the **Twitter US Airline Sentiment** dataset: 14,481 tweets written to six US
airlines by 7,699 users over 8 days in February 2015. Crowd workers labelled each tweet with one of ten
complaint reasons or as not a complaint. The data has real user ids, real timestamps and real text. Nothing in
this section is simulated except the mechanism's own random noise and, in section 6, the random subsets of the
real users. It is one dataset from one domain, so read the numbers as measurements on this data and the shapes
of the trade-offs as what should transfer. The synthetic demo file that ships with the tool is not used for
any result.

Terms used in the tables:

- A **count** (or cell) is the number of distinct users who raised one theme on one day. There are 80
  complaint counts (10 themes × 8 days) with an average of 90 users.
- The **cap** is the largest number of cells one user may count in. Unless stated otherwise it is 4.
- **Error of one count** is the mean absolute difference between the released count and the exact count from
  the human labels with no cap and no noise, averaged over the 80 counts and over 400 independent releases.
- **Error of a theme total** is the relative error of a theme's eight-day total, for the median theme.

### 1. Why contributions have to be bounded

![Why contributions have to be bounded](docs/figures/contributions.png)

62% of users wrote once. 460 users (6.0%) wrote five or more records and account for 24% of all records; one
wrote 62. The user with the widest footprint appears in 18 different (theme, day) cells. Noise sized to hide a
user who changes one count does nothing for that user, so each user is limited to a fixed number of cells: a
cap of 4 keeps 97.7% of all user-cells, a cap of 2 keeps 87.7% and a cap of 1 keeps 68.0%.

### 2. Privacy against accuracy

![The privacy and accuracy trade-off](docs/figures/privacy_utility.png)

| Epsilon | Noise on one count (95% range) | Error of one count, users (5th to 95th percentile of releases) | Error of a theme total, median theme | Three largest themes identified |
|---|---:|---|---:|---:|
| 0.1 | ±120 | 40.1 (32.9 to 47.8) | 24.2% | 84% |
| 0.2 | ±60 | 20.3 (16.8 to 23.8) | 12.7% | 99% |
| 0.5 | ±24 | 8.7 (7.2 to 10.3) | 5.6% | 100% |
| 1 | ±12 | 5.1 (4.4 to 5.9) | 3.8% | 100% |
| 2 | ±6 | 3.5 (3.1 to 4.0) | 3.6% | 100% |
| 5 | ±2 | 2.9 (2.7 to 3.0) | 2.8% | 100% |

Discrete Laplace noise, cap 4. At epsilon 1 a count is off by 5.1 users on an average of 90, and the three
largest themes are identified in every one of the 400 releases. Halving epsilon doubles the noise. Raising it
beyond 2 buys little, because the remaining error (2.6 users) comes from the cap and not from the noise. Small
themes pay most: the smallest theme has 57 user-days in total, and its total is off by 24% at epsilon 1
against 2.7% for the largest.

### 3. Choosing the cap

![Choosing the cap](docs/figures/cap_tradeoff.png)

| Cap (cells per user) | Share of the true count kept | Error from the cap alone | Error at epsilon 1, Laplace | Error at epsilon 1, Gaussian | Error at epsilon 0.2, Laplace |
|---|---:|---:|---:|---:|---:|
| 1 | 62.6% | 33.6 | 33.6 | 33.9 | 34.2 |
| 2 | 84.8% | 13.7 | 13.9 | 15.1 | 17.7 |
| 3 | 93.6% | 5.8 | 6.9 | 9.8 | 16.6 |
| **4** | 97.1% | 2.6 | 5.1 | 9.1 | 20.5 |
| 6 | 99.1% | 0.8 | 6.2 | 10.6 | 30.2 |
| 8 | 99.6% | 0.3 | 8.0 | 12.1 | 40.4 |
| 12 | 99.9% | 0.1 | 12.0 | 14.7 | 59.4 |
| 18 | 100.0% | 0.0 | 17.9 | 18.1 | 90.3 |

The error has a minimum. Below it the cap discards real feedback; above it the noise needed to hide one user
grows faster than the signal recovered. The minimum is at a cap of 4 for epsilon 1 and at 3 for epsilon 0.2,
where noise is more expensive. Laplace noise grows in proportion to the cap and Gaussian noise with its square
root, so Laplace is better at every cap below 18 and the two are level there (17.9 against 18.1).

### 4. Where the error comes from

![Where the error comes from](docs/figures/error_sources.png)

| Pipeline | Error of one count, users | Error of a theme total, median theme | Three largest themes identified |
|---|---:|---:|---:|
| Human labels, cap of 4, no noise | 2.6 | 2.8% | 100% |
| Human labels, noise, no cap | 4.0 | 2.5% | 100% |
| **Human labels, cap and noise (the privacy cost)** | 5.1 | 3.8% | 100% |
| Trained classifier, no privacy steps | 19.0 | 27.0% | 100% |
| Keyword rules, no privacy steps | 28.8 | 30.9% | 0% |
| Trained classifier, cap and noise | 17.8 | 21.4% | 100% |
| Keyword rules, cap and noise | 30.1 | 30.3% | 0% |

All rows at epsilon 1. The privacy steps cost 5.1 users per count. Replacing the human labels by an automatic
classifier costs 19.0 (trained) or 28.8 (keyword rules) before any privacy step, and the keyword rules get the
three largest themes wrong. On this data, a better classifier would help several times more than a larger
epsilon.

![How well themes are assigned](docs/figures/classifier_quality.png)

| Classifier | Accuracy, 11 themes (95% interval) | Macro F1 | F1, complaint or not |
|---|---|---:|---:|
| Always the largest theme | 0.373 | n/a | n/a |
| Keyword rules, no training | 0.535 (0.525 to 0.546) | 0.377 | 0.705 |
| TF-IDF + logistic regression, out of fold | 0.617 (0.608 to 0.626) | 0.488 | 0.868 |

The trained classifier is scored out of fold, with all tweets of a user in the same fold. Intervals are from a
bootstrap over users; the difference in accuracy between the two classifiers is +0.073 to +0.090. Eleven-way
assignment of short tweets against a single crowd-worker label is hard for both. No language-model classifier
was evaluated.

### 5. Finding a rise in complaints

![Finding a surge in complaints](docs/figures/spike_detection.png)

| Users complaining about a cancelled flight | 02-17 | 02-18 | 02-19 | 02-20 | 02-21 | 02-22 | 02-23 | 02-24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact count (never released) | 77 | 28 | 31 | 39 | 114 | 229 | 142 | 36 |
| One release at epsilon 1 (±12) | 73 | 29 | 34 | 34 | 106 | 223 | 136 | 37 |
| One release at epsilon 0.2 (±60) | 90 | 56 | 15 | -15 | 176 | 257 | 175 | 31 |

| Epsilon | Rises found (of the 20 in the exact counts) | Cancelled-flight surge found | False alarms per release |
|---|---:|---:|---:|
| 0.2 | 25% | 35% | 0.08 |
| 0.5 | 62% | 95% | 0.31 |
| 1 | 83% | 100% | 0.22 |
| 2 | 88% | 100% | 0.20 |
| 5 | 90% | 100% | 0.02 |

A rise is a day on which a theme stands more than three standard deviations (counting variation plus privacy
noise) above the median of its other days, and at least 1.5 times that median. The exact counts contain 20
rises, most of them on 22 and 23 February, when the number of tweets in the file roughly doubles and
cancelled-flight complaints rise three to six times. At epsilon 1 the surge is found in every release; at 0.2
the noise on a count (±60) is wider than most rises.

### 6. Small populations and small segments

![Where privacy gets expensive](docs/figures/population_and_segments.png)

Error of a theme total (median theme) when the whole pipeline is rerun on random subsets of the users; the
range is over twelve subsets:

| Users in the data | Epsilon 0.2 | Epsilon 1 | Epsilon 5 |
|---|---|---|---|
| 384 | 236% (214% to 278%) | 49% (43% to 60%) | 10% (8% to 12%) |
| 769 | 120% (101% to 135%) | 23% (19% to 27%) | 5% (4% to 6%) |
| 1,924 | 49% (43% to 55%) | 10% (9% to 11%) | 4% (3% to 5%) |
| 3,849 | 24% (21% to 26%) | 6% (5% to 6%) | 4% (3% to 5%) |
| 7,699 | 13% | 4% | 3% |

One release at epsilon 1 with every count split by airline (six times as many cells for the same budget):

| Airline (segment) | Complaint user-days | Error of a theme total, median theme | Three largest themes identified |
|---|---:|---:|---:|
| United | 2,144 | 7.7% | 100% |
| US Airways | 1,727 | 11.6% | 92% |
| American | 1,436 | 12.6% | 97% |
| Southwest | 1,031 | 16.8% | 60% |
| Delta | 716 | 29.6% | 100% |
| Virgin America | 169 | 78.3% | 13% |

Differential privacy protects individuals by making small counts unreliable. With a few hundred users, or in a
segment of that size, the theme mix at epsilon 1 is mostly noise. The reports print the noise range next to
each number for this reason.

### 7. Does the privacy claim hold under attack?

![Attacking the release](docs/figures/privacy_audit.png)

| Mechanism | Epsilon claimed | Epsilon demonstrated by the attack (lower bound, 95% confidence) | Result |
|---|---:|---:|---|
| This project, discrete Laplace | 0.5 | 0.45 | no violation |
| This project, discrete Laplace | 1 | 0.93 | no violation |
| This project, discrete Laplace | 2 | 1.98 | no violation |
| This project, discrete Gaussian (delta 1e-6) | 1 | 0.33 | no violation |
| Shortcut: count users but skip the cap | 1 | 6.79 | **claim violated** |
| Shortcut: count records, not users | 1 | 8.99 | **claim violated** |

The attacker knows every other user's data and has to decide whether one user is present: the one who appears
in the most cells (27 tweets, 18 cells). Each row is 100,000 releases with that user and 100,000 without,
through the same counting code and exact samplers the product uses. For Laplace noise the test is the
likelihood-ratio test, which no other test can beat. It demonstrates a privacy loss just under the claim at
every epsilon: no violation, and no more noise than needed. The Gaussian figure is far below its claim because
an (epsilon, delta) statement is tight only for events too rare to show up in 100,000 runs. The two shortcuts
claim the same epsilon with less noise; the attack shows a loss of at least 6.8 and 9.0, and those figures are
capped by the number of runs. A lower bound under the claim is not a proof; the argument is in
[docs/privacy.md](docs/privacy.md).

Protocol, further tables and threats to validity are in [docs/evaluation.md](docs/evaluation.md). The
reasoning behind each design decision is in [docs/case-study.md](docs/case-study.md).

## Quick start

Python 3.10 or newer.

```bash
git clone https://github.com/BehroozRazeghi/private-feedback-intelligence
cd private-feedback-intelligence
python -m venv .venv && source .venv/bin/activate
pip install -e '.[api,ml]'
pfi demo
```

`pfi demo` writes a synthetic feedback file (1,500 invented users, with a rise in reliability complaints
planted in one week) and runs the whole pipeline on it. The numbers differ a little on every run because the
noise is drawn fresh:

```text
Synthetic feedback written to data/demo/feedback.csv (invented users and text).

Themes, 2026-01-05 to 2026-02-23 (8 windows)
user-level differential privacy, epsilon 1; each user counts in at most 3 cells; discrete laplace noise, 95% of cells within ±9 of the capped count

theme                            users     ±  share  trend
Feature requests                   363    23  20.6%  ▆█▇▆▆▆▅▇
Reliability                        346    23  19.6%  ▃▃▃▂▃█▃▂
Usability                          292    23  16.6%  ▄██▇▇▅▆▇
Performance                        254    23  14.4%  ██▃▇▅▅▇▄
Pricing and billing                211    23  12.0%  ▇█▇▄█▄▆▇
Support                            196    23  11.1%  ▆█▇█▄▄▄█
Privacy and security               101    23   5.7%  █▇▃█▄▅▂█

Rise: Reliability in 2026-02-09: 105 against a usual 37

"users" is the number of distinct users per theme and window, summed over windows, after the cap and with noise added. Counts near the ± value are noise.
```

On standard error, for the curator only:

```text
[curator only, not private] 1500 users, 3153 records read, 0 rows dropped {'duplicate': 0, 'outside_windows': 0, 'empty': 0, 'bad_time': 0}; the cap kept 75.2% of user-cells and limited 167 users
```

### Web interface

```bash
pfi serve                      # http://127.0.0.1:8000
```

![Web interface: curator side on the left, released table on the right](docs/figures/web_interface.png)

Everything left of the black line describes the raw data and stays with the curator. Everything right of it is
computed from the released table. The screenshot shows the synthetic demo data.

### Your own data

```bash
export PFI_SECRET="$(python -c 'import secrets; print(secrets.token_hex(32))')"    # key for user pseudonyms; keep it

# 1. What will the noise be? Reads no data and costs nothing.
pfi plan --epsilon 1 --cap 3 --windows 12

# 2. Curator only: how uneven is the data? Helps to choose the cap. Not private.
pfi profile feedback.csv --user-col customer_id --time-col created_at --text-col comment

# 3. The private release. The date range comes from the calendar, not from the data.
pfi release feedback.csv --user-col customer_id --time-col created_at --text-col comment \
    --taxonomy product --window week --start 2026-01-05 --end 2026-03-29 \
    --epsilon 1 --cap 3 --ledger customers.ledger.json --budget 4 --out q1.release.json

# 4. Anything made from the release file can be shared.
pfi report q1.release.json --html q1.html
pfi budget customers.ledger.json
```

| `--classifier` | Needs | Notes |
|---|---|---|
| `keyword` (default) | nothing | Rules from the theme list. No training; lowest accuracy. |
| `model` | `pip install '.[ml]'` and a file from `pfi train` | TF-IDF and logistic regression. Train it on labelled feedback other than the file you release from. |
| `llm` | `pip install '.[llm]'` and `PFI_LLM_URL` | Any OpenAI-compatible endpoint, one record per request. Use a server on your own network. Not evaluated. |
| `labels` | a column of theme ids | For feedback that is already tagged. |

`--taxonomy` takes `product`, `airline` or the path of your own JSON file
([examples/shop_taxonomy.json](examples/shop_taxonomy.json)). The same steps from Python are in
[examples/python_api.py](examples/python_api.py); the HTTP API is described in [docs/api.md](docs/api.md).

## Choosing settings

| Decision | Start with | Why (from the results above) |
|---|---|---|
| Epsilon per release | 1; consider 0.5 when the data has several thousand users | At 1, a count is off by 5.1 users on an average of 90; at 0.2 by 20.3, and most rises are lost |
| Cap | The number of cells an active user typically touches; 3 or 4 was best on the eight days measured here | Error is lowest at 4 for epsilon 1 and 3 for epsilon 0.2; a cap of 1 discards 37% of the count |
| Noise | Discrete Laplace | 5.1 against 9.1 users of error at a cap of 4; Gaussian only draws level at a cap of 18 |
| Windows | The longest window that still answers the question | Every extra window spreads the same users and the same budget over more cells |
| Segments | Only large segments | United (2,144 complaint user-days) is off by 7.7%, Virgin America (169) by 78% |
| Classifier | The best one you can train on labelled feedback from another period | Classification error (19.0 to 28.8 users) is larger than the privacy cost (5.1) |
| Budget | A total per user population and a renewal period, written down | Releases add up for users who appear in each of them |

## How it works

![How one user is bounded](docs/figures/release_mechanics.png)

For a fixed theme list, a fixed list of windows and segments, and a classifier that labels each record on its
own, a release is epsilon-differentially private with discrete Laplace noise and (epsilon,
delta)-differentially private with discrete Gaussian noise, with respect to adding or removing all feedback of
one user. The argument has three steps. Which cells a user touches depends only on that user's records. If
there are more than `cap`, a random subset is kept, with randomness that does not depend on the data, so one
user changes at most `cap` counts by one each. Noise calibrated to that bound is added to every cell of the
table, including empty ones. Everything a report shows is computed from the noisy table.

The mechanism is two modules without dependencies (`dp.py`, `release.py`). Ingestion, classifiers, reports,
the API and the command line sit around them and never see the exact counts except to hand the curator's
diagnostics back to the curator. [docs/architecture.md](docs/architecture.md) has the details and
[docs/privacy.md](docs/privacy.md) the threat model, the full argument and its limits.

## Reproducing the results

![What the evaluation covers](docs/figures/evidence.png)

```bash
pip install -e '.[bench,figures,test]'
export PFI_AIRLINE_CSV=/path/to/Tweets.csv     # from Kaggle; see benchmarks/README.md
python benchmarks/dataset_profile.py
python benchmarks/classification.py
python benchmarks/utility.py
python benchmarks/privacy_audit.py
bash scripts/render_diagrams.sh                # redraws every chart and diagram from results/
```

The whole evaluation takes a minute or two on a laptop CPU. The experiments are seeded and write aggregate
results to `results/`. The evaluation file is public but is not redistributed here.

## Project layout

```text
src/private_feedback_intelligence/
  dp.py          exact samplers, calibration, zCDP accounting, budget ledger
  release.py     contribution bounding, the released table, totals, shares, rises
  ingest.py      CSV reading, pseudonyms, redaction, time windows
  classify.py    keyword, trained and language-model classifiers
  taxonomy.py    theme lists (taxonomies/product.json, taxonomies/airline.json)
  audit.py       lower bound on epsilon from a distinguishing attack
  report.py      text and HTML views of a release
  api.py, web/   HTTP API and the web interface
  cli.py         the pfi command
benchmarks/      the four evaluation scripts
results/         aggregate result files behind every number and chart
docs/            evaluation, case study, privacy model, architecture, interfaces, deployment, licences, figures
scripts/         chart and diagram generators
tests/           57 tests: no network, no data file, no key
examples/        a custom theme list and the Python API in one file
```

## Limitations

- **The curator sees everything.** This is central differential privacy: whoever runs the tool holds the raw
  feedback. It protects users from readers of the releases, not from the operator.
- **One dataset, one domain, eight days.** Airline tweets are short and public. Support tickets or survey
  answers will have a different contribution pattern and different classifier accuracy.
- **The cap in the headline numbers was chosen on the evaluation data.** 4 is the value the cap experiment
  found best. A deployment has to choose its cap from policy, public data or an earlier period; caps of 3 and
  6 give similar results here.
- **Parameters chosen by looking at the confidential data are not covered** by the accounting: the cap, the
  date range, the segment list and the theme list should be fixed in advance.
- **The classifier must not be trained on the file it labels.** Otherwise one user's label depends on other
  users' text and the bound on a user's influence no longer holds. In the evaluation the trained classifier
  stands in for one trained on earlier labelled feedback.
- **Budgets add up over time.** A user who writes every week is in every weekly release. The ledger adds the
  releases; choosing the total and a renewal period is a policy decision, and there is no mechanism here that
  spends less for repeated releases.
- **The ledger is bookkeeping.** It refuses releases beyond the budget but cannot stop someone from deleting
  the file or releasing the same users under another name.
- **Pseudonyms and redaction are hygiene.** They keep obvious identifiers out of working data and do not make
  text anonymous.
- **The audit is a test, not a proof.** It gives a lower bound for one user and one family of tests.
- **Not run:** the language-model classifier against a live model (its client is tested with a stand-in
  server), the container image (it is built in CI), and any second dataset.

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). The evaluation dataset has its own licence (CC
BY-NC-SA 4.0) and is not part of this repository ([docs/dependency-licenses.md](docs/dependency-licenses.md)).
