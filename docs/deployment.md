# Deployment

The service is for the curator. It holds raw feedback while it runs, so it belongs inside the network where
that feedback already lives.

## Local

```bash
pip install -e '.[api,ml]'
export PFI_SECRET="$(python -c 'import secrets; print(secrets.token_hex(32))')"
pfi serve --data-dir data/server --budget 3            # http://127.0.0.1:8000
```

## Container

```bash
docker build -t private-feedback-intelligence .
docker run --rm -p 127.0.0.1:8000:8000 -v pfi-ledgers:/data -e PFI_SECRET -e PFI_BUDGET=3 private-feedback-intelligence
```

The image runs as an unprivileged user, listens on `$PORT` (default 8000) and writes only budget ledgers,
under `/data`. Mount `/data` on storage that survives restarts: losing a ledger loses the record of what has
been spent. The image is built and exercised in CI; it was not built in the environment where this release was
prepared.

## Configuration

| Variable | Meaning | Default |
|---|---|---|
| `PFI_SECRET` | Key for user pseudonyms. Long, random, stored with the data it protects. | the command line warns and uses a fixed value; the server draws a key that lasts until restart |
| `PFI_API_KEYS` | Comma-separated bearer keys for `/api` routes | none: open to whoever can reach the port |
| `PFI_BUDGET` | Total epsilon per user population (container only; `--budget` elsewhere) | 3 |
| `PFI_MODEL` | Path of a classifier written by `pfi train`; enables the `model` classifier in the service | none |
| `PFI_LLM_URL`, `PFI_LLM_MODEL`, `PFI_LLM_KEY` | An OpenAI-compatible endpoint; enables the `llm` classifier | none |
| `PORT` | Listening port | 8000 |

## Before real feedback goes in

1. **Bind to localhost or put it behind your sign-in.** The service has bearer keys, not user accounts.
   Terminate TLS in a reverse proxy.
2. **Set `PFI_SECRET`** and keep it. Pseudonyms are only stable across runs with the same key, and the ledger
   is only meaningful if the same people keep the same pseudonyms.
3. **Decide the budget policy** and write it down: total epsilon per user population, the renewal period if
   any, and who may spend it. See [privacy.md](privacy.md#limits) on budgets over time.
4. **Fix the theme list, the window scheme and the cap** before looking at the data. `pfi profile` exists to
   help choose a cap; what it prints is not private.
5. **Keep the language-model endpoint in house** if you use one. It receives feedback text.
6. **Put ledgers under backup and change control.** The ledger refuses releases beyond the budget; it does not
   stop someone from deleting it.

## Operations

- **Memory.** Datasets live in memory: roughly the size of the redacted text plus overhead. The upload limit
  is 50 MB.
- **Speed.** Exact noise for a grid of a few thousand cells takes well under a second. Classification
  dominates: keyword rules and the TF-IDF model handle tens of thousands of records in seconds; a language
  model takes as long as one request per record takes.
- **Scaling out.** The ledger is a file with one writer. Run one instance per user population, or move the
  ledger to a store with transactions before running several.
- **Logs.** The service logs warnings and errors only, never request bodies. Do not turn on body logging in a
  proxy in front of it.
- **Health.** `GET /health` returns the version and needs no key.

## Using the in-house model gateway

The language-model classifier speaks the OpenAI chat protocol, so it works with llama.cpp, vLLM, Ollama, or
the gateway from [sovereign-ai-engine](https://github.com/BehroozRazeghi/sovereign-ai-engine):

```bash
export PFI_LLM_URL=http://gateway.internal:8080/v1
export PFI_LLM_MODEL=local
pfi release feedback.csv --classifier llm --start 2026-01-05 --end 2026-03-29 --epsilon 1
```

This path is implemented and tested against a stand-in server. Its accuracy has not been measured.
