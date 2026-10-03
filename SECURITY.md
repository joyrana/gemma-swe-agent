# Security

## Threat model

The agent clones and **executes untrusted repository code** (test suites, build scripts,
setup hooks) and executes **model-generated commands**. Both are treated as hostile.

Assets to protect: host filesystem, credentials (`.env`, SSH keys, cloud credentials,
GitHub/HF tokens), network access, other experiments' data, and the integrity of evaluation
results.

## Sandbox requirements (implemented in Phase 1; enforced by config today)

| Control | Default (`configs/base.yaml`) |
|---------|------------------------------|
| Isolation | Docker container per task (`sandbox.backend: docker`) |
| Network | disabled (`network: none`) |
| CPU / memory / PIDs | 2 CPUs / 4096 MB / 512 |
| Per-command timeout | 300 s; process group killed on timeout |
| Root filesystem | read-only; writable workspace mount only |
| Capabilities | all dropped; no privileged mode; non-root user |
| Output capture | stdout/stderr truncated at 1 MB; exit codes recorded |
| Secrets | none mounted or passed as env; `denied_paths` blocked for tool reads |

`sandbox.backend: local_unsafe` and `sandbox.allow_secrets: true` are rejected unless
`isolated_research_environment: true` is also set — use only inside a disposable VM.

## Assumptions

* The Docker daemon and kernel are trusted and patched. Container escape via kernel
  vulnerabilities is out of scope; run on a dedicated machine/VM for large experiments.
* The model-serving process (outside the sandbox) is trusted and holds `HF_TOKEN`; it never
  forwards environment variables into the sandbox.
* Logs pass through a redaction filter; nevertheless, do not run with production
  credentials in the environment.

## Evaluation integrity

Patches that modify tests, CI, or lint/test configuration (see
`reward.reward_hacking.protected_path_globs`) are rejected or penalized before any reward is
granted. Dedicated adversarial tests land in Phase 7.

## Reporting a vulnerability

Please do not open a public issue. Email the maintainers (address to be added to the
repository profile) with a description and reproduction; expect acknowledgement within
7 days.
