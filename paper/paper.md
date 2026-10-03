# Post-Training Gemma 4 into a Repository-Level Software-Engineering Agent with Execution-Guided Reinforcement Learning

*Draft skeleton. Every number in this document must be generated from a recorded experiment
directory by `scripts/analyze_results.py` (Phase 8+). Until then it reads `[RESULT_PENDING]`.*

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

Models and revisions, hardware, task sets, budgets, seeds, statistical tests.

| Item | Value |
|------|-------|
| Base model / revision | [RESULT_PENDING] |
| Evaluation sets (n tasks) | [RESULT_PENDING] |
| Hardware | [RESULT_PENDING] |
| Seeds | [RESULT_PENDING] |

## 11 Results

| ID | Configuration | Resolved % (95% CI) | Regression % | Tool calls (median) | Tokens (median) | vs. | p (Holm) |
|----|--------------|--------------------|--------------|--------------------|-----------------|-----|----------|
| E0 | Base + prompting | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | — | — |
| E1 | Base + tools | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | E0 | [RESULT_PENDING] |
| E2 | SFT | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | E0 | [RESULT_PENDING] |
| E3 | SFT + tools | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | E1 | [RESULT_PENDING] |
| E4 | SFT + execution feedback | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | E3 | [RESULT_PENDING] |
| E5 | SFT + preference | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | E4 | [RESULT_PENDING] |
| E6 | SFT + RL | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | E4 | [RESULT_PENDING] |
| E7 | SFT + preference + RL | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | E6 | [RESULT_PENDING] |
| E8 | Full structured agent | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | [RESULT_PENDING] | E7 | [RESULT_PENDING] |

## 12 Ablation Studies

Component ablations vs E8 and reward ablations vs E6: [RESULT_PENDING]

## 13 Error Analysis

Failure categories (navigation, diagnosis, wrong file, implementation, test failure,
regression, tool misuse, context, timeout, reward hacking): [RESULT_PENDING]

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
