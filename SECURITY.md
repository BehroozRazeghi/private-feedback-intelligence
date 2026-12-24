# Security

## Reporting a problem

Please report security or privacy problems privately through GitHub's "Report a vulnerability" button on the
repository's Security tab, not in a public issue. Include the version, what you did, and what happened. You
should get a first answer within a week. A flaw in the privacy argument or in a sampler counts as a security
problem.

## What the project protects, and what it leaves to you

| Concern | What the project does | What you still need to do |
|---|---|---|
| Learning about one user from a release | User-level differential privacy: a per-user cap and calibrated integer noise on every cell. Stated precisely in `docs/privacy.md`. | Fix the theme list, windows, segments and cap without looking at the confidential data. Use a classifier that was not trained on it. |
| Many releases adding up | A budget ledger charged before noise is drawn; a release over budget is refused | Decide the budget and its renewal period. Protect the ledger file: it is bookkeeping, not enforcement. |
| Exact figures leaking | Diagnostics are returned separately, printed on standard error, and kept left of the boundary in the web interface. Release files contain none; tests assert it. | Do not paste curator-side numbers into shared documents. |
| Raw identifiers in working data | User ids become HMAC-SHA256 pseudonyms; e-mail addresses, handles, links and long numbers are removed from text | Set `PFI_SECRET` and keep it secret. Pseudonyms and redaction reduce exposure; they do not anonymise text. |
| Feedback text leaving the network | Keyword rules and the trained classifier run locally. The language-model classifier sends one redacted text per request to the endpoint you configure. | Point `PFI_LLM_URL` at a model on your own network. |
| Who may call the API | Optional bearer keys (`PFI_API_KEYS`); `/health` and the page itself need none | Bind to localhost or put the service behind your own sign-in and TLS. There are no user accounts. |
| What is stored | The service keeps feedback in memory and writes only ledgers. The command line writes what you ask it to. | Treat release files as shareable and everything else (input files, trained models, ledgers with notes) as confidential. |
| Weak randomness or numerical leaks | Noise comes from `random.SystemRandom` through exact integer samplers; no floating-point noise | Do not replace the samplers with library floating-point ones. `fast_noise` is for benchmarks only. |
| Untrusted files | Trained classifiers are pickles | Load only model files you created. |

## Not in scope

- An untrusted curator. Whoever runs the software sees raw feedback.
- Side channels such as the timing of individual noise draws.
- Anything published outside the released table: screenshots of the curator side, exported diagnostics, raw
  rows.
