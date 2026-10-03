# Contributing

## Workflow

1. One coherent change per PR, with tests. Small commits using conventional prefixes
   (`feat:`, `fix:`, `test:`, `docs:`, `refactor:`, `exp:`).
2. Before every commit: `make check` (ruff, mypy --strict, pytest, config validation) and
   read your own `git diff`.
3. Update the relevant file in `docs/` whenever behaviour or architecture changes.

## Research rules

* Never report a number that is not produced from a recorded experiment directory.
* Never tune on the test split; never train on evaluation repositories.
* Report failed and negative runs; the experiment registry keeps all of them.
* A PR that adds an experiment must say: what changed, which hypothesis, compared against
  what, on which dataset/config, and how to reproduce it.

## Never commit

API keys, tokens, `.env`, model weights, private datasets, large generated artifacts.

## Style

Typed Python 3.11+, small functions, explicit interfaces, dependency injection, no global
state. Comments explain research decisions, not syntax.
