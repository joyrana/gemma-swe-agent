# Evaluation

> Status: **ablation matrix implemented (Phase 0); evaluator in Phase 2.**

## Levels

1. **Unit tasks** — tiny controlled repositories shipped in `tests/` fixtures.
2. **Internal benchmark** — curated engineering tasks with hidden tests.
3. **SWE-bench** — Lite (dev for development, test for reporting) and Verified; start with
   ≤ 20-instance subsets at development tier.

Each evaluated instance records: repository, base commit, issue, environment (image digest),
generated patch, tests run, result.

## Ablations

`configs/ablations.yaml` defines E0–E8, four component ablations of E8 and two reward
ablations of E6. Inspect with:

```bash
gemma-swe config ablations --base configs/evaluation.yaml
```

Each row lists what it is compared against and which hypothesis that comparison tests.
Statistical procedure: `docs/research_spec.md` §2.1.
