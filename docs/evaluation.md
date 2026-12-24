# Evaluation

This document reports what was measured, on which data, and how. Every number is read from a file in
`results/` that a script in `benchmarks/` wrote; [benchmarks/README.md](../benchmarks/README.md) explains how
to run them again.

![What the evaluation covers](figures/evidence.png)

## Data

**Twitter US Airline Sentiment** (Crowdflower "Data for Everyone", distributed on Kaggle under CC BY-NC-SA
4.0): tweets addressed to six US airlines in February 2015. Crowd workers marked each tweet as positive,
neutral or negative, and gave negative tweets one of ten reasons. The file has what the problem needs and what
synthetic data cannot give: the real distribution of how much each user writes, real timestamps, real text,
and labels made by people.

How the file is used:

- The user is the Twitter handle, replaced by a keyed pseudonym at ingestion. The time window is the day. The
  segment, where one is used, is the airline the tweet is addressed to.
- The human label is the theme: the ten negative reasons are the complaint themes ("Can't Tell" becomes
  `other_complaint`), and every positive or neutral tweet is `not_a_complaint`.
- 155 rows repeat a tweet id and are read once; 4 tweets dated before the first day are dropped. That leaves
  **14,481 tweets from 7,699 users over 8 days** (2015-02-17 to 2015-02-24).
- The file is not in this repository. Result files contain aggregates only: no tweet text and no handles.

The **target** of the accuracy experiments is the exact number of distinct users per complaint theme and day,
computed from the human labels with no cap and no noise: 80 cells with an average of 90 users. The theme
`not_a_complaint` is part of every release (its cells are counted, capped and noised like the others) but is
left out of the error measures, which are about complaints.

The bundled demo file is synthetic and is used only to try the product. No number in this document comes from
it.

## 1. Who contributes

`benchmarks/dataset_profile.py` → `results/dataset_profile.json`

| Records written by one user | Users | Share of users | Records | Share of records |
|---|---:|---:|---:|---:|
| 1 | 4,751 | 61.7% | 4,751 | 32.8% |
| 2 | 1,518 | 19.7% | 3,036 | 21.0% |
| 3 to 4 | 970 | 12.6% | 3,248 | 22.4% |
| 5 to 8 | 361 | 4.7% | 2,113 | 14.6% |
| 9 to 16 | 80 | 1.0% | 883 | 6.1% |
| 17 or more | 19 | 0.2% | 450 | 3.1% |

Most users wrote once. A small group wrote a lot: one user wrote 62 records, and the top 1% of users wrote
7.8% of all records. Counted in (theme, day) cells, the widest footprint of a single user is 18 cells, and the
average is 1.47.

| Cap (cells per user) | 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| User-cells kept | 68.0% | 87.7% | 94.9% | 97.7% | 99.2% | 99.7% | 99.9% | 100.0% |

![Why contributions have to be bounded](figures/contributions.png)

This is the reason for the two decisions at the centre of the design. Counting distinct users instead of
records removes the effect of someone repeating the same complaint on the same day. Capping the number of
cells per user gives every user the same, small bound on what they can change, at the price of discarding part
of what the most active users wrote.

## 2. Assigning themes

`benchmarks/classification.py` → `results/classification.json`

Two classifiers are scored against the human labels on all 14,481 tweets. The keyword rules were written from
general knowledge of airline complaints, without looking at the tweets, and need no training. The trained
classifier (TF-IDF over words and word pairs, logistic regression) is scored out of fold: five folds, with all
tweets of a user in the same fold, so each tweet is labelled by a model that never saw that user.

| Method | Accuracy (11 themes) | Macro F1 (11 themes) | Macro F1 (10 complaint themes) | F1, complaint or not | Distance between true and predicted theme shares |
|---|---|---:|---:|---:|---:|
| Always the largest theme | 0.373 | n/a | n/a | n/a | n/a |
| Keyword rules, no training | 0.535 (0.525 to 0.546) | 0.377 | 0.350 | 0.705 | 0.187 |
| TF-IDF + logistic regression, out of fold | 0.617 (0.608 to 0.626) | 0.488 | 0.462 | 0.868 | 0.089 |

| Theme | Tweets | F1, keyword rules | F1, trained model | True share | Share predicted by the trained model |
|---|---:|---:|---:|---:|---:|
| Not a complaint | 5,402 | 0.64 | 0.75 | 37.3% | 31.4% |
| Customer service | 2,885 | 0.50 | 0.63 | 19.9% | 17.5% |
| Late flight | 1,648 | 0.57 | 0.66 | 11.4% | 12.7% |
| Other complaint | 1,175 | 0.15 | 0.33 | 8.1% | 10.6% |
| Cancelled flight | 829 | 0.58 | 0.70 | 5.7% | 6.5% |
| Lost luggage | 719 | 0.62 | 0.66 | 5.0% | 6.0% |
| Bad flight | 575 | 0.35 | 0.38 | 4.0% | 4.9% |
| Booking | 523 | 0.24 | 0.39 | 3.6% | 5.0% |
| Flight attendant | 475 | 0.22 | 0.37 | 3.3% | 4.2% |
| Long lines | 177 | 0.18 | 0.30 | 1.2% | 1.1% |
| Damaged luggage | 73 | 0.10 | 0.19 | 0.5% | 0.1% |

![How well themes are assigned](figures/classifier_quality.png)

Eleven-way theme assignment on short tweets is hard, and both methods are far from the labels: the trained
model is right 62% of the time. Three things put that in context. The labels are a single reason chosen by
crowd workers for tweets that often contain several. Whether a tweet is a complaint at all is recognised much
better (F1 0.87). And the themes with distinctive vocabulary (cancelled flight, late flight, lost luggage) are
found far more reliably than the vague ones (other complaint, bad flight). The last column of the first table
is what matters for analytics: how far the predicted theme mix is from the true one.

The accuracy intervals are 95% intervals from a bootstrap over users (1,000 resamples, all tweets of a user
kept together). The trained model is more accurate than the keyword rules by 0.073 to 0.090.

No language-model classifier was evaluated. The client exists (`--classifier llm`) and is tested against a
stand-in server; its accuracy on this data is unknown.

## 3. Privacy against accuracy

`benchmarks/utility.py` → `results/utility.json`, part `epsilon`

Each row is 400 independent releases of the same grid with a cap of 4, compared with the target. The range
next to the Laplace error is the 5th to 95th percentile of the per-release error, which shows how much one
release can differ from the average. Gaussian releases use delta 1e-06.

| Epsilon | Noise std per cell (Laplace) | Error per cell, Laplace (5th to 95th percentile of releases) | Error per cell, Gaussian | Theme total error, median theme | Smallest theme | Largest theme | Top 3 themes right | Share distance |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| 0.05 | 113.1 | 79.2 (65.5 to 94.9) | 167.6 | 47.3% | 448% | 11.8% | 56% | 0.152 |
| 0.1 | 56.6 | 40.1 (32.9 to 47.8) | 84.1 | 24.2% | 228% | 6.6% | 84% | 0.084 |
| 0.2 | 28.3 | 20.3 (16.8 to 23.8) | 42.3 | 12.7% | 107% | 3.8% | 99% | 0.043 |
| 0.5 | 11.3 | 8.7 (7.2 to 10.3) | 17.4 | 5.6% | 44% | 2.7% | 100% | 0.018 |
| 1 | 5.6 | 5.1 (4.4 to 5.9) | 9.1 | 3.8% | 24% | 2.7% | 100% | 0.010 |
| 2 | 2.8 | 3.5 (3.1 to 4.0) | 5.3 | 3.6% | 11% | 2.7% | 100% | 0.006 |
| 5 | 1.1 | 2.9 (2.7 to 3.0) | 3.4 | 2.8% | 5% | 2.6% | 100% | 0.004 |
| 10 | 0.4 | 2.7 (2.6 to 2.8) | 2.9 | 2.8% | 4% | 2.7% | 100% | 0.004 |

![The privacy and accuracy trade-off](figures/privacy_utility.png)

- The error of a count follows the noise down to about epsilon 1 and then levels off at the error the cap
  causes by itself (2.6 users per cell). Above epsilon 2 more budget buys almost nothing at this cap.
- At epsilon 1 a (theme, day) count is off by 5.1 users on an average of 90, the eight-day total of the median
  theme by 3.8%, and the three largest themes are identified correctly in every release.
- Small themes pay most. The smallest theme has 57 user-days in total, and its total is off by 24% at epsilon
  1. A report must show the noise range next to such a number, which is why the product does.
- At this cap the discrete Laplace mechanism has roughly half the error of the discrete Gaussian at the same
  epsilon. The Gaussian mechanism becomes competitive only when one user can change many cells (next section).

## 4. Choosing the cap

`results/utility.json`, part `cap`

| Cap | True count kept | Error from the cap alone | Laplace, epsilon 1 | Gaussian, epsilon 1 | Laplace, epsilon 0.2 | Gaussian, epsilon 0.2 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 62.6% | 33.6 | 33.6 | 33.9 | 34.2 | 40.3 |
| 2 | 84.8% | 13.7 | 13.9 | 15.1 | 17.7 | 33.0 |
| 3 | 93.6% | 5.8 | 6.9 | 9.8 | 16.6 | 37.1 |
| 4 | 97.1% | 2.6 | 5.1 | 9.1 | 20.5 | 41.9 |
| 6 | 99.1% | 0.8 | 6.2 | 10.6 | 30.2 | 51.7 |
| 8 | 99.6% | 0.3 | 8.0 | 12.1 | 40.4 | 59.4 |
| 12 | 99.9% | 0.1 | 12.0 | 14.7 | 59.4 | 72.4 |
| 18 | 100.0% | 0.0 | 17.9 | 18.1 | 90.3 | 89.3 |

![Choosing the cap](figures/cap_tradeoff.png)

The error has a minimum. Below it, the cap discards real feedback: a cap of 1 keeps 63% of the true count.
Above it, the noise needed to hide one user grows faster than the signal that is recovered. At epsilon 1 the
best cap for Laplace noise is 4; at epsilon 0.2 it is 3, because noise is more expensive there. Laplace noise
grows in proportion to the cap and Gaussian noise with its square root, so the two curves meet at the highest
cap (17.9 against 18.1 at epsilon 1).

The best cap was found by looking at the data, and the headline numbers use it. Section 9 says what that
means.

## 5. Small populations and small segments

`results/utility.json`, parts `users` and `segments`

Random subsets of the users, with the whole pipeline rerun on each subset (twelve subsets per size, one
hundred releases each; discrete Laplace, cap 4). "Total error" is the relative error of a theme's eight-day
total, for the median theme; the range in brackets is the smallest and largest value over the twelve subsets.

| Users | Epsilon 0.2: total error | top 3 right | Epsilon 1: total error | top 3 right  | Epsilon 5: total error | top 3 right   |
|---|---|---:|---|---:|---|---:|
| 384 | 236% (214% to 278%) | 4% | 49% (43% to 60%) | 40% | 10% (8% to 12%) | 95% |
| 769 | 120% (101% to 135%) | 13% | 23% (19% to 27%) | 82% | 5% (4% to 6%) | 98% |
| 1,924 | 49% (43% to 55%) | 50% | 10% (9% to 11%) | 99% | 4% (3% to 5%) | 100% |
| 3,849 | 24% (21% to 26%) | 82% | 6% (5% to 6%) | 100% | 4% (3% to 5%) | 100% |
| 7,699 | 13% | 99% | 4% | 100% | 3% | 100% |

One release at epsilon 1 with every count split by airline (six times the cells for the same epsilon, because
a user's cap covers the whole grid):

| Airline | Tweets | Complaint user-days | Error per cell | Theme total error, median theme | Top 3 themes right |
|---|---:|---:|---:|---:|---:|
| United | 3,820 | 2,144 | 4.1 | 7.7% | 100% |
| US Airways | 2,913 | 1,727 | 4.2 | 11.6% | 92% |
| American | 2,604 | 1,436 | 4.3 | 12.6% | 97% |
| Southwest | 2,420 | 1,031 | 4.0 | 16.8% | 60% |
| Delta | 2,220 | 716 | 4.0 | 29.6% | 100% |
| Virgin America | 504 | 169 | 3.9 | 78.3% | 13% |

![Where privacy gets expensive](figures/population_and_segments.png)

Differential privacy protects individuals by making small counts unreliable, and both tables show it. With a
few hundred users the theme mix at epsilon 1 is mostly noise; a product with that little feedback needs a
larger epsilon, longer windows, or fewer themes. A segment behaves like a population of its own size: the
largest airline is measured to 7.7%, the smallest (169 complaint user-days over eight days and ten themes)
cannot be read at all.

## 6. Where the error comes from

`results/utility.json`, part `decomposition` (epsilon 1, cap 4, discrete Laplace)

| Pipeline | Error per cell | Theme total error, median theme | Top 3 themes right | Share distance |
|---|---:|---:|---:|---:|
| Human labels, cap, no noise | 2.6 | 2.8% | 100% | 0.004 |
| Human labels, noise, no cap | 4.0 | 2.5% | 100% | 0.009 |
| Human labels, cap and noise (the release) | 5.1 | 3.8% | 100% | 0.010 |
| Trained classifier, no cap, no noise | 19.0 | 27.0% | 100% | 0.074 |
| Keyword rules, no cap, no noise | 28.8 | 30.9% | 0% | 0.145 |
| Trained classifier, cap and noise | 17.8 | 21.4% | 100% | 0.073 |
| Keyword rules, cap and noise | 30.1 | 30.3% | 0% | 0.147 |

![Where the error comes from](figures/error_sources.png)

The privacy steps cost 5.1 users per cell. Replacing the human labels with an automatic classifier costs 19.0
with the trained model and 28.8 with keyword rules, before any privacy step. On this data, at this epsilon,
improving the classifier would help several times more than relaxing privacy. The keyword rules also get the
three largest themes wrong, which the privacy steps never do.

The trained classifier does slightly better with the cap than without it (17.8 against 19.0). The two sources
of error partly cancel here; this was not investigated further and should not be read as a benefit of the cap.

## 7. Finding rises

`results/utility.json`, part `spikes`

A rise is a day on which a theme stands more than three standard deviations above the median of its other days
and is at least 1.5 times that median. The standard deviation combines counting variation and the privacy
noise, so the same rule becomes more cautious as epsilon falls. Applied to the exact counts it marks 20 rises.
17 of them fall on 22 and 23 February: the number of tweets in the file roughly doubles on 22 and 23 February
(3,073 and 3,026 against about 1,400 on other days), and complaints about cancelled flights rise much more
than that.

| Day | 02-17 | 02-18 | 02-19 | 02-20 | 02-21 | 02-22 | 02-23 | 02-24 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exact users (never released) | 77 | 28 | 31 | 39 | 114 | 229 | 142 | 36 |
| After the cap of 4 | 76 | 27 | 30 | 39 | 112 | 223 | 136 | 35 |
| One release, epsilon 1 (±12) | 73 | 29 | 34 | 34 | 106 | 223 | 136 | 37 |
| One release, epsilon 0.2 (±60) | 90 | 56 | 15 | -15 | 176 | 257 | 175 | 31 |

| Epsilon | Real rises found | Cancelled-flight surge found (21 to 23 Feb) | False alarms per release |
|---|---:|---:|---:|
| 0.05 | 1% | 1% | 0.07 |
| 0.1 | 10% | 3% | 0.07 |
| 0.2 | 25% | 35% | 0.08 |
| 0.5 | 62% | 95% | 0.31 |
| 1 | 83% | 100% | 0.22 |
| 2 | 88% | 100% | 0.20 |
| 5 | 90% | 100% | 0.02 |

![Finding a surge in complaints](figures/spike_detection.png)

At epsilon 1 the release finds 83% of the rises and every release finds the cancelled-flight surge. At epsilon
0.2 the noise range of a cell (±60) is wider than most rises, and only the largest ones survive. Even at
epsilon 5 not every rise is found: the ones in small themes are a handful of users, and with noise in the
picture the rule no longer calls them. False alarms are rare: at most 0.31 per release of 80 cells.

## 8. Attacking the privacy claim

`benchmarks/privacy_audit.py` → `results/privacy_audit.json`

A mechanism that is epsilon-differentially private limits how well anyone can tell from its output whether a
given user is in the data: for every test, the true positive rate is at most exp(epsilon) times the false
positive rate, plus delta. The audit turns that around. It runs a mechanism 100,000 times on the real data
with one user and 100,000 times without, applies a test, and converts the observed error rates into a lower
bound on epsilon that holds with 95% confidence (Clopper-Pearson bounds on both rates, with the error
probability split over the thresholds tried). The attacker is as strong as the definition allows: they know
every other user's data and the mechanism, and only have to decide whether the one user is present.

The user is the one who touches the most cells: 27 tweets in 18 (theme, day) cells. For the Laplace releases
the test is the likelihood-ratio test, which is the best possible one. The releases go through the same
counting and bounding code and the same exact samplers as the product.

| Mechanism | Claimed epsilon | Delta | Change one user causes in the attacked statistic | Lower bound shown by the attack | Verdict |
|---|---:|---|---:|---:|---|
| Release as shipped, discrete Laplace | 0.5 | 0 | 4 | 0.45 | no violation found |
| Release as shipped, discrete Laplace | 1 | 0 | 4 | 0.93 | no violation found |
| Release as shipped, discrete Laplace | 2 | 0 | 4 | 1.98 | no violation found |
| Release as shipped, discrete Gaussian | 1 | 1e-06 | 4 | 0.33 | no violation found |
| Shortcut: distinct users, no cap, noise for one cell | 1 | 0 | 18 | 6.79 | violated |
| Shortcut: record counts, noise for one record | 1 | 0 | 27 | 8.99 | violated |

![Attacking the release](figures/privacy_audit.png)

- For the release as shipped with Laplace noise, the attack demonstrates 0.45, 0.93 and 1.98 against claims of
  0.5, 1 and 2. The bound never exceeds the claim, and it comes close to it, so the noise is neither too small
  nor wastefully large.
- For the Gaussian release the bound is 0.33 against a claim of 1. This is expected: the (epsilon, delta)
  statement for Gaussian noise is tight only for events far rarer than 100,000 runs can show.
- Without the cap, the user moves 18 cells while the noise is sized for one. With record counts, the user's
  cells move by 27 records in total. Both shortcuts claim epsilon 1; the attack shows at least 6.8 and 9.0,
  and those figures are limited by the number of runs, not by the mechanisms.

A lower bound below the claim does not prove the claim. It shows that this attack, on this user, found no
violation. The proof is the argument in [privacy.md](privacy.md); the audit is a test that the code implements
what the argument assumes, and it is the kind of test that catches the two shortcuts.

## 9. Threats to validity

- **One dataset, one domain, eight days.** Airline tweets are short, public and angry. Support tickets, survey
  answers or app reviews will have a different contribution pattern and different classifier accuracy. The
  shape of the trade-offs should carry over; the numbers will not.
- **The cap was chosen on the evaluation data.** The headline results use a cap of 4 because the cap
  experiment found it best. A deployment cannot tune the cap on its confidential data for free. Nearby caps (3
  or 6) give similar results at epsilon 1, so the conclusion does not depend on hitting the optimum exactly.
- **Labels are noisy.** The human labels are one reason per tweet from crowd workers. Classifier accuracy
  against them understates agreement with a careful reader, and the "exact" counts inherit their noise.
- **The trained classifier saw other users of the same file.** It is scored out of fold by user, which is fair
  for accuracy. For privacy it stands in for a classifier trained on earlier, separately labelled feedback: a
  classifier fitted on the confidential file itself would make each label depend on other users' text, and the
  guarantee is stated for classifiers that do not.
- **Benchmarks use a fast sampler.** The accuracy experiments draw noise with numpy from the same
  distributions as the exact samplers (the tests compare the two). The audit uses the exact samplers.
- **The audit covers one user and threshold tests.** It is the strongest test for the Laplace release on that
  user, not a search over all users or all attacks.
- **Rises are defined by one rule.** Recall is measured against what the same rule finds in the exact counts,
  not against an external record of what happened at the airlines that week.
- **The volume change on 22 and 23 February** may partly reflect how the dataset was collected. The
  experiments treat the file as given.

## 10. Reproducing

```bash
pip install -e '.[bench,figures,test]'
export PFI_AIRLINE_CSV=/path/to/Tweets.csv          # see benchmarks/README.md
python benchmarks/dataset_profile.py
python benchmarks/classification.py
python benchmarks/utility.py
python benchmarks/privacy_audit.py                  # about a minute
bash scripts/render_diagrams.sh                     # charts and diagrams from results/
pytest
```

The accuracy experiments are seeded and reproduce to the last digit on the same file and library versions. The
SHA-256 of the file the published results were computed on is recorded in every result file.
