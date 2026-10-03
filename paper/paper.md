# Post-Training Gemma 4 into a Repository-Level Software-Engineering Agent with Execution-Guided Reinforcement Learning

*Draft. Every number in this document is generated from recorded experiment artefacts by
`gemma-swe report paper` (only `research` / `full_benchmark` tier runs are admitted). Regions
between `<!-- BEGIN:x -->` / `<!-- END:x -->` markers are machine-written; everything else is
prose. Until research runs exist, values read `[RESULT_PENDING]`.*

## Abstract

[RESULT_PENDING]

## 1 Introduction

Motivation: repository-level issue resolution requires navigation, diagnosis, editing,
execution and repair. We study which of these capabilities are improved by post-training an
open model (Gemma 4) and which by agent structure, under controlled ablations, while keeping
architecture, security and final review with human engineers.

Contributions (to be confirmed by results): (i) an open, reproducible pipeline from agent
trajectories to SFT, preference optimization and execution-guided RL; (ii) a pre-registered
ablation study (E0–E8) isolating post-training and agent-structure effects; (iii) an
integrity-checked execution reward with an adversarial reward-hacking test suite;
(iv) [RESULT_PENDING].

## 2 Related Work

Benchmarks: SWE-bench [@jimenez2024swebench]. Agent scaffolds: SWE-agent
[@yang2024sweagent], OpenHands [@wang2024openhands], Agentless [@xia2024agentless], ReAct
[@yao2023react]. Training SWE agents: SWE-Gym [@pan2024swegym], SWE-RL [@wei2025swerl].
Methods: LoRA [@hu2022lora], QLoRA [@dettmers2023qlora], DPO [@rafailov2023dpo], PPO
[@schulman2017ppo], GRPO [@shao2024deepseekmath]. *To be expanded; verify all citations.*

## 3 Research Questions

H1–H4 as pre-registered in `docs/research_spec.md` §2, including decision rules.

## 4 System Architecture

See `docs/architecture.md`. Figure: [RESULT_PENDING — generated in Phase 10]

## 5 Dataset Construction

Sources, repository-level split, leakage checks. Dataset statistics table: [RESULT_PENDING]

## 6 Post-Training Method

SFT curriculum A–E with LoRA/QLoRA; hyperparameters from `configs/sft.yaml`.

## 7 Agent Architecture

Prompt-only, unconstrained and structured modes (`docs/agent.md`).

## 8 Execution-Guided Reward

Reward formula, coefficients (explicitly untuned), integrity checks.

## 9 Reinforcement Learning

Environment, action space, algorithm, rollout budget. [RESULT_PENDING]

## 10 Experimental Setup

Models and revisions, hardware, task sets, budgets, seeds, statistical tests
(pre-registered in `docs/research_spec.md` §2.1: exact McNemar on per-task resolution,
seeded paired bootstrap for efficiency, Holm–Bonferroni across primary comparisons,
Wilson intervals for rates).

<!-- BEGIN:setup -->
| Item | Value |
|------|-------|
| Base model / revision | [RESULT_PENDING] |
| Evaluation sets (n tasks) | [RESULT_PENDING] |
| Hardware | [RESULT_PENDING] |
| Seeds | [RESULT_PENDING] |
<!-- END:setup -->

## 11 Results

<!-- BEGIN:results -->
| id | description | resolved [95% CI] | regression | tool calls | tokens | n | status |
|---|---|---|---|---|---|---|---|
| E0 | Base Gemma 4 + simple prompting (issue + retrieved files -> patch, one shot). | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | excluded: tier smoke |
| E1 | Base Gemma 4 + repository tools in an unconstrained loop. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | excluded: tier smoke |
| E2 | SFT adapter + simple prompting. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | not run |
| E3 | SFT adapter + repository tools. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | excluded: tier smoke |
| E4 | SFT adapter + tools + execution feedback and repair. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | excluded: tier smoke |
| E5 | SFT + preference-optimized adapter, same agent as E4. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | not run |
| E6 | SFT + RL adapter, same agent as E4. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | not run |
| E7 | SFT + preference + RL adapter, same agent as E4. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | not run |
| E8 | Full structured agent (planner/explorer/coder/debugger/reviewer) on E7 weights. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | excluded: tier smoke |
| E8_no_planning | E8 without the planning stage. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | excluded: tier smoke |
| E8_no_repository_search | E8 without repository search tools. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | not run |
| E8_no_execution_feedback | E8 without execution feedback (patch is produced blind). | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | not run |
| E8_no_repair_loop | E8 with feedback reported but no repair iterations. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | excluded: tier smoke |
| E6_no_reward_efficiency | RL adapter trained with efficiency weight = 0. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | not run |
| E6_no_patch_minimality | RL adapter trained with minimality weight = 0. | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | not run |
<!-- END:results -->

Figure 1 (`paper/figures/resolution.png`): resolution with 95% intervals. [RESULT_PENDING]

## 12 Ablation Studies

Paired comparisons (ablation vs. its declared comparator, same tasks, same conditions; any
condition mismatch is printed in the notes column).

<!-- BEGIN:ablations -->
| ablation | vs | tests | n | Δ resolved | discordant (base/abl) | p (McNemar) | p (Holm) | Δ median tool calls [95% CI] | notes |
|---|---|---|---|---|---|---|---|---|---|
| E1 | E0 | H3 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E2 | E0 | H1 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E3 | E1 | H1 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E4 | E3 | H2 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E5 | E4 | H2 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E6 | E4 | H2 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E7 | E6 | H2 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E8 | E7 | H3,H4 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E8_no_planning | E8 | H3 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E8_no_repository_search | E8 | H3 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E8_no_execution_feedback | E8 | H2,H3 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E8_no_repair_loop | E8 | H3 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E6_no_reward_efficiency | E6 | H2 | — | [RESULT_PENDING] | — | — | — | — | not run |
| E6_no_patch_minimality | E6 | H2 | — | [RESULT_PENDING] | — | — | — | — | not run |
<!-- END:ablations -->

Figure 2 (`paper/figures/efficiency.png`): resolution vs. median tool calls. [RESULT_PENDING]

## 13 Error Analysis

Rule-based primary failure category per unresolved task (`evaluation/error_analysis.py`);
a hand-audited sample and its agreement rate must accompany these counts.

<!-- BEGIN:errors -->
[RESULT_PENDING]
<!-- END:errors -->

Figure 3 (`paper/figures/errors.png`). [RESULT_PENDING]

## 14 Human-Agent Collaboration

H4 study: [RESULT_PENDING — untested until the human study in research spec §2.4 is run]

## 15 Limitations

Contamination risk on public benchmarks; Python-heavy evaluation; tests as a correctness
proxy; model scale actually trained; [RESULT_PENDING].

## 16 Ethical and Security Considerations

Untrusted-code execution in sandboxes; no private code; responsibility boundary for
security-sensitive changes; Gemma terms of use.

## 17 Conclusion

[RESULT_PENDING]
