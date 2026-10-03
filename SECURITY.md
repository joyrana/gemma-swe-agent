# Security

## Threat model

The agent clones and **executes untrusted repository code** (test suites, build scripts,
setup hooks) and **model-generated commands and edits**. Both are treated as hostile.
Assets: host filesystem, credentials (`.env`, SSH keys, cloud credentials, GitHub/HF tokens),
network, other experiments' data, and the integrity of evaluation results.

## Controls (implemented)

| Area | Control | Where |
|------|---------|-------|
| Isolation | Docker container per task attempt (`sandbox.backend: docker`, default) | `environment/sandbox.py` |
| Network | `--network none` | 〃 |
| Resources | `--cpus`, `--memory` (= `--memory-swap`, no swap), `--pids-limit` | 〃 |
| Filesystem | `--read-only` root + tmpfs `/tmp`; only the task workspace is mounted | 〃 |
| Privileges | `--cap-drop ALL`, `no-new-privileges`, host uid (non-root) in mount mode | 〃 |
| Runaway processes | `timeout --signal=KILL` inside the container + host-side timeout; local backend kills the whole process group | 〃 |
| Output | stdout/stderr captured and truncated (`max_output_bytes`); exit codes recorded | 〃 |
| Secrets | no host env vars reach sandboxed processes (fixed allow-list); `HOME` is a scratch dir | 〃 |
| Git | we always clone (repo's own `.git/config` never used); hooks, fsmonitor, ssh command, credential helpers disabled; system/global config ignored | `environment/repository.py` |
| Paths | agent paths reject absolute paths, `..`, symlink escapes, `.git/**` and the credential deny-list (`.env`, `.ssh`, `.aws`, `.netrc`, keys…) | 〃 |
| Patches | every path in a patch is validated before `git apply` | 〃 |
| Tool arguments | pydantic validation; revision/test-id allow-lists prevent option injection | `tools/` |
| Prompt injection | repository content is labelled as data in the system prompt; tools cannot reach the network or host | `agent/prompts.py` |
| Logs | regex + key-based secret redaction before anything is written | `agent/events.py` |
| Evaluation integrity | fresh checkout + test files restored before hidden tests; integrity checks reject test tampering, runner hijacking, under-test detection | `evaluation/evaluator.py`, `training/integrity.py` |

`sandbox.backend: local_unsafe` (host execution with a scrubbed env and rlimits) and
`sandbox.allow_secrets: true` are refused unless `isolated_research_environment: true` — use
them only inside disposable VMs (e.g. CI runners).

SWE-bench mode (`sandbox.sync: patch`) keeps the official image's `/testbed` and therefore runs
without a read-only root (the conda environment and caches live there); network, capability,
resource and timeout controls still apply.

## Assumptions

* The Docker daemon and host kernel are trusted and patched; kernel-level container escapes
  are out of scope. Run large experiments on dedicated machines/VMs.
* The model-serving process is trusted and holds `HF_TOKEN`; it never forwards environment
  variables into sandboxes.
* Redaction is defence in depth: do not run with production credentials in the environment.

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting on this
repository ("Security" tab → "Report a vulnerability"); expect acknowledgement within 7 days.
