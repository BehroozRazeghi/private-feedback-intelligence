# Case study: publishing what customers said without exposing who said it

## The problem

A product team reads feedback to decide what to fix. The useful output is small: which themes come up, how
many people raise them, and what changed this week. That output gets pasted into planning documents, shared
with other teams, sometimes with partners. The input is the opposite: free text tied to accounts, often with
names, order numbers and grievances in it.

The usual answer is to aggregate and call it anonymous. That fails in a specific way. A count of "3 enterprise
customers complained about billing in week 12" can be about one identifiable customer. A weekly series lets a
reader subtract last week from this week. And the customers who write the most, the ones most recognisable to
anyone who knows the account, have the largest effect on every number.

This project takes the stricter route: release only numbers that would be almost the same if any one
customer's entire feedback were removed, and state that as a guarantee with a parameter.

## Where the starting point was

The handover (version 0.8.0) had the right skeleton in about two hundred lines: a fixed theme list, a global
cap on each user's contribution across the theme-by-window grid, and an exact integer sampler for Laplace
noise. Its own notes listed what was missing: real feedback with timestamps (its evidence was weak labels on
software changelogs, not customer feedback), and it called its mechanism educational, with no claim about
repeated releases. Reading the code showed three more gaps:

- When a user exceeded the cap, the cells kept were the first ones in alphabetical order. That is valid for
  privacy, but it systematically favours themes that sort early.
- There was no accounting across releases, and the HTTP API refused private releases for that reason. A
  guarantee per release says little if nobody adds the releases up.
- Nothing tested the privacy claim itself. Unit tests checked that code ran, not that the output protected
  anyone.

## Decisions

**Count users, not records.** The statistic is the number of distinct users per theme, window and segment. For
a product team this is also the better number: ten complaints from one account are one unhappy customer.

**One cap across the whole grid.** Each user counts in at most `cap` cells in total. A cap per window would be
simpler to explain but lets a user who writes every week change every week's numbers, and the noise would have
to grow with the number of windows. With one global cap, the bound on a user is the same whether the release
covers a week or a year.

**Choose the kept cells at random, with randomness that does not depend on the data.** When a user exceeds the
cap, which cells to keep has to be decided without looking at anyone else. An early draft of this release
seeded that choice with a hash of the input file, for reproducibility. That is wrong: adding one user changes
the hash and reshuffles every other user's selection, so one user could move far more than `cap` cells. The
seed is now drawn fresh for each release. This is the kind of mistake that looks harmless in code review and
that the sensitivity test in the test suite is there to catch.

**Exact integer noise, kept and extended.** The handover already avoided floating-point noise, which is a
known way to lose the guarantee in practice. This release keeps that property, parameterises the Laplace
sampler by epsilon, adds the discrete Gaussian of Canonne, Kamath and Steinke with zero-concentrated
accounting, and computes the noise range that reports show next to each number.

**A ledger that refuses.** Every release is charged to a budget file before noise is drawn. Refusing before
drawing matters: a release that is computed and then withheld has still been computed.

**Two sides in every interface.** The curator needs exact diagnostics to choose a cap: how uneven the data is,
how much the cap discards. Those numbers are not private. The command line prints them on standard error, the
API returns them under a key named `curator_only`, and the web interface draws a line down the screen. The
release file contains none of them, and tests assert that.

**Reports that show their own noise.** Every number in a report comes with its range. A team that sees "12
users, ±23" does not open a ticket about it.

**A fixed, public theme list.** Private topic discovery is a research problem with weak utility at this scale.
A theme list written by the team in advance is how most teams work anyway, and it keeps the guarantee simple.

## What the measurements changed

The evaluation runs on 14,481 real tweets to airlines from 7,699 users, with human labels.

**The cap has a best value, and it is small.** Before measuring, a generous cap looked safer for accuracy. The
data says otherwise: 62% of users wrote once, a cap of 4 already keeps 97.7% of user-cells, and every extra
unit of cap adds noise to every cell for the benefit of a handful of users. At epsilon 1 the error is 33.6
users per cell at a cap of 1, 5.1 at 4, and 17.9 at 18.

![Choosing the cap](figures/cap_tradeoff.png)

**Laplace beats Gaussian here.** The Gaussian mechanism is the usual recommendation for high-dimensional
releases because its noise grows with the square root of the sensitivity. With a small cap that advantage does
not materialise: at a cap of 4 and epsilon 1, Laplace gives 5.1 users of error per cell and Gaussian 9.1. The
default is Laplace; the Gaussian mechanism stays as an option for wide releases with a high cap.

**Privacy is not the main source of error. The classifier is.** At epsilon 1 the cap and the noise together
cost 5.1 users per cell. Replacing human labels with the trained classifier costs 19.0, and with keyword rules
28.8. Anyone weighing "can we afford privacy" on this kind of data should first ask how good their theme
assignment is.

![Where the error comes from](figures/error_sources.png)

**The claim is tight.** The audit's best attack shows a privacy loss of at least 0.93 for a claimed 1. A much
lower figure would have meant wasted accuracy; a higher one, a bug. The same attack measures 6.8 and 9.0 on
the two shortcut designs, which claim the same epsilon and have less noise and better-looking accuracy.

**Small is expensive.** With 384 users instead of 7,699, theme totals at epsilon 1 are off by 49%. The
smallest airline segment cannot be read at all. This is not a defect to engineer away: it is the protection.

## Trade-offs, in one place

| Choice | Gain | Cost |
|---|---|---|
| Smaller epsilon | Stronger guarantee, more releases per budget | Noise grows in inverse proportion; at 0.2 only 25% of rises are found |
| Smaller cap | Less noise per cell | Discards feedback from active users: 32% of user-cells at a cap of 1 |
| More windows, themes or segments | Finer picture | Same budget and cap spread over more cells; small cells drown |
| Laplace | Lower error at small caps, no delta | Error grows linearly with the cap |
| Gaussian | Better composition over many releases, better at high caps | About twice the error at a cap of 4 |
| Keyword rules | No training data, nothing to maintain | Accuracy 0.54 against 0.62 for the trained model |
| Trained classifier | Better theme mix | Needs labelled feedback that is not the confidential file |
| Fixed theme list | Simple, strong guarantee | New themes appear only when someone adds them |

## What is not done

- No evaluation of the language-model classifier. It is the most likely way to close the classifier gap, and
  it is implemented, but it was not run against a model.
- One dataset from one domain. A second, from support tickets or app reviews, would show how far the numbers
  move.
- No private selection of parameters. The cap is chosen by the curator from non-private diagnostics.
- No continual-release mechanism. Weekly releases compose by simple addition; tree-based mechanisms for
  running counts would use the budget better over long periods.
- No protection against the curator. A deployment that cannot trust its operator needs local privacy or secure
  aggregation, which is a different system.

## What I would do next

Run the language-model classifier against a model served in house and add it to the error decomposition;
evaluate on a second dataset with weekly windows over several months; and replace simple addition in the
ledger with a mechanism designed for repeated releases.
