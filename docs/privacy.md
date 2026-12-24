# Privacy model

This document says who is protected against whom, what exactly is promised, why the promise holds, and where
it ends. The short version is in the [README](../README.md#the-guarantee).

![How one user is bounded](figures/release_mechanics.png)

## Who is trusted

The model is central differential privacy with a trusted curator.

| Party | Sees | Trusted? |
|---|---|---|
| Curator: the person or service that runs this software | Raw feedback, user ids, exact diagnostics | Yes. The software does not protect feedback from its own operator. |
| Readers of a release: colleagues, other teams, the public | The released table and anything computed from it | No. The guarantee is about what they can learn. |
| A classifier service, if one is used | Redacted feedback text, one record at a time | It sees text, so it must be inside the curator's trust boundary: a model on your own network. |

The adversary is any reader of releases, with any side knowledge, including knowledge of every other user's
feedback. The question the guarantee answers is how much such a reader can learn about one user from the
releases.

## What is released

One release is a table with a noisy integer for **every** cell of a fixed grid: theme × time window × segment.
The value of a cell before noise is the number of distinct users with at least one record in that cell, after
each user has been limited to at most `cap` cells. The table is published together with the parameters it was
made with: the theme list, the windows, the segments, epsilon, delta, the cap and the mechanism. Totals,
shares, rankings, rises and noise ranges are computed from the table and add no privacy cost.

Nothing else is released. In particular the release does not contain the number of records, the number of
users, which cells were empty before noise, or how many users the cap affected.

## The guarantee

Fix the theme list, the list of windows, the list of segments and the cap before looking at the confidential
data, and use a classifier that assigns a theme to each record as a function of that record alone. Then:

- With discrete Laplace noise, a release is **epsilon-differentially private**.
- With discrete Gaussian noise, a release is **(epsilon, delta)-differentially private**; more precisely it
  satisfies rho-zero-concentrated differential privacy with rho = cap / (2 sigma²).

Both statements are **user-level**, for the add-or-remove neighbouring relation: two datasets are neighbours
when one is the other plus all records of one user. So the release distribution changes by at most a factor
exp(epsilon) (plus delta) whether a given user's entire feedback is present or absent, no matter how much that
user wrote.

Several releases from the same user population compose. Laplace releases add their epsilons. Gaussian releases
add their rho values and are converted together to (epsilon, delta) at the ledger's delta with epsilon = rho +
2·sqrt(rho·ln(1/delta)); the ledger total is the Laplace sum plus that figure. The ledger refuses a release
that would take the total past the budget, before any noise is drawn.

## Why it holds

1. **A user's cells depend only on that user.** The set of cells a user touches is determined by their own
   records, because windows and segments come from the record and the theme comes from a per-record
   classifier.
2. **The cap is applied per user with randomness independent of the data.** If a user touches more than `cap`
   cells, `cap` of them are kept, chosen with a random seed drawn for the release. Which cells one user keeps
   does not depend on any other user. The seed is not derived from the data: a seed computed from the file
   would change every user's selection when one user is added, and the bound below would be lost.
3. **So one user changes at most `cap` cells, each by exactly one.** Adding or removing a user changes the
   count vector by a vector of zeros and ones with at most `cap` ones: L1 sensitivity `cap`, L2 sensitivity
   sqrt(cap). This is checked directly on random data in `tests/test_release.py`.
4. **Noise is calibrated to that sensitivity.** Discrete Laplace noise with scale cap / epsilon on every cell
   gives epsilon-DP for an integer vector with L1 sensitivity `cap`. Discrete Gaussian noise with variance
   sigma² on every cell gives (cap / (2 sigma²))-zCDP for L2 sensitivity sqrt(cap) (Canonne, Kamath and
   Steinke, 2020).
5. **Noise goes on every cell, including empty ones,** so the set of cells that appear in a release reveals
   nothing.
6. **Everything after that is post-processing** of the released table.

The samplers are the exact rejection samplers of Canonne, Kamath and Steinke, implemented with integer and
rational arithmetic and operating-system randomness. They do not use floating-point noise, which is known to
leak through the gaps between representable numbers.

## What the evaluation adds to the argument

An argument can be right while the code is wrong. `benchmarks/privacy_audit.py` attacks the code: with 100,000
releases on real data with and without the user who touches the most cells, the best possible test shows a
privacy loss of at least 0.93 for a claimed epsilon of 1, and never more than the claim at any tested epsilon.
The same attack on two designs that skip step 2 or count records instead of users shows 6.8 and 9.0 for a
claimed 1. Details are in [evaluation.md](evaluation.md#8-attacking-the-privacy-claim).

## Limits

These are the conditions and gaps a user of this software should know. None of them is hidden in the numbers
above; each is a place where the promise stops.

- **The curator sees everything.** This is not local differential privacy and not encryption. Raw feedback is
  on the curator's machine, and the web service holds it in memory while it runs.
- **Curator diagnostics are exact.** The contribution profile, the share of user-cells the cap keeps and the
  counts of dropped rows are computed from raw data. They are for choosing parameters and must not be shared.
  The command line prints them on standard error and the web interface keeps them left of the boundary for
  that reason.
- **Parameters chosen from the data are outside the accounting.** If the cap, epsilon, the date range or the
  segment list are tuned by looking at the confidential data, that choice leaks a little and is not charged to
  the ledger. Set them from policy, from public knowledge, or from an older period.
- **The theme list is fixed and public.** There is no private discovery of new themes. A theme list written
  after reading the confidential feedback encodes what was read.
- **The classifier must not learn from the data it labels.** A model trained on the confidential file makes
  one user's label depend on other users' text, and step 1 fails. Train on separate, earlier or public data. A
  trained model file can also memorise phrases from its training text; treat it as confidential if the
  training text was.
- **The privacy unit is the user id.** A person with two accounts is protected per account. A group of k users
  acting together is protected with k times epsilon.
- **Budgets add up over time.** A user who writes every week is in every weekly release, so weekly releases at
  epsilon 1 cost 52 a year for that user. Disjoint time windows do not help at user level. In practice the
  choice is between fewer releases, a smaller epsilon per release, or a stated renewal period (a budget per
  quarter means the guarantee is per user per quarter). The ledger makes the sum visible; the policy is yours.
- **The ledger is bookkeeping, not enforcement.** It is a file keyed by the name you give the user population.
  Releasing the same population under another name, or deleting the file, defeats it. In an organisation it
  belongs under change control.
- **Pseudonyms and redaction are hygiene, not guarantees.** Keyed pseudonyms keep raw ids out of working data,
  and redaction removes obvious identifiers from text before classification. Neither makes text anonymous.
- **Small counts are unreliable by design.** A cell whose true count is near the noise range cannot be read.
  This is the protection working, and the reports show the range so that it is not mistaken for signal.
- **Timing is not hidden.** The exact samplers use rejection sampling, whose running time depends on the draw.
  An adversary who can time individual noise draws is outside this threat model.
- **The audit is a test, not a proof.** It gives a lower bound for one user and one family of attacks.

## Choosing epsilon and the cap

There is no universal right value. The evaluation gives a feel for the trade on one real dataset (7,699 users,
cells averaging 90 users); `pfi plan` and the web interface show the noise for any setting before any budget
is spent.

| Epsilon per release | Noise per cell at a cap of 3 (95% range) | What it is good for, going by the evaluation |
|---|---:|---|
| 0.2 | ±45 | Large populations only (several thousand users per window); totals of large themes; rises are mostly lost |
| 0.5 | ±18 | Theme totals and rankings; large rises |
| 1 | ±9 | Totals, rankings, most rises; a common default for a single release |
| 2 | ±4 | Small themes and small segments start to be readable; little gain for large ones |

For the cap, start from how many cells a typical user touches. In the evaluation data 68% of user-cells
survive a cap of 1, 88% a cap of 2 and 97.7% a cap of 4, and the lowest error was at a cap of 4 for epsilon 1
and 3 for epsilon 0.2. More windows or segments in one release mean more cells per user, and a cap that was
generous for a month is tight for a year.

Use discrete Laplace unless the cap is large: it had less error at the same epsilon for every cap below 18 in
the evaluation, where the two were level, and it needs no delta. If you use the Gaussian mechanism, delta
should be much smaller than one over the number of users.

## References

- C. Dwork, F. McSherry, K. Nissim, A. Smith. Calibrating Noise to Sensitivity in Private Data Analysis. TCC
  2006.
- C. Canonne, G. Kamath, T. Steinke. The Discrete Gaussian for Differential Privacy. NeurIPS 2020.
- M. Bun, T. Steinke. Concentrated Differential Privacy: Simplifications, Extensions, and Lower Bounds. TCC
  2016.
- I. Mironov. On Significance of the Least Significant Bits for Differential Privacy. CCS 2012.
- M. Jagielski, J. Ullman, A. Oprea. Auditing Differentially Private Machine Learning: How Private is Private
  SGD? NeurIPS 2020.
