# Reliability Boundaries for Defense Decision Support

## A Four-Architecture Monte Carlo Comparison: LLM-Only, LLM+LLM-Guard, NeSy+LLM, and NeSy+LLM (Mitigated)

**Distribution:** Public / Unclassified  
**Audience:** Defense Executives, Program Managers, and Technical Evaluators  
**Positioning:** Decision-support analysis; this study is not a field-performance benchmark.

---

## Executive Summary

Defense AI decisions are governed by asymmetric cost: rare catastrophic failures can dominate mission risk more than average-case performance can offset. This paper evaluates four architecture options under matched edge-heavy stress conditions.

1. LLM-only
2. LLM with LLM-based semantic guardrail (nearest competitor)
3. NeSy+LLM (deterministic symbolic constraints)
4. NeSy+LLM with explicit high-complexity mitigations

### Key findings (observed in simulation, n=120,000)

- **Catastrophic risk hierarchy is decisive:** LLM-only **8.74%**, LLM+LLM-Guard **2.5117%**, NeSy+LLM **0.0225%**, NeSy+LLM (Mitigated) **0.0050%** (see **Figure 1**).
- **Nearest competitor helps but does not close the safety gap:** LLM+LLM-Guard lowers catastrophic rate by **6.23 percentage points** vs LLM-only, but remains **2.49 points** above baseline NeSy (see **Figure 1** and **Figure 3**).
- **Tail-risk separation remains large:** CVaR@99 is **0.9881** (LLM-only), **0.9129** (LLM+LLM-Guard), **0.3963** (NeSy+LLM), **0.3210** (NeSy-Mitigated) (see **Figure 2**).
- **Abstention remains an operations requirement:** LLM+LLM-Guard ~**526** abstentions per 1,000 decisions, NeSy-Mitigated ~**563** per 1,000.

### Decision implication

If catastrophic downside dominates, deterministic-constraint architectures outperform model-on-model guardrail stacks in this study. The tradeoff is operational: lower catastrophic risk requires explicit escalation design and staffing.

---

## 1. Problem Context

High-consequence defense decision support differs from conventional enterprise AI because loss is asymmetric and policy constrained. Distribution shift and edge-case behavior materially degrade model reliability in real-world settings [1]. Reject-option behavior can improve safety at the cost of throughput [2].

This creates a procurement challenge: prioritize average completion, or prioritize bounded policy compliance under uncertainty.

---

## 2. Objective and Scope

### Objective

Compare four architecture classes under a common stress regime to quantify:

- Mission failure
- Catastrophic violation
- Abstention burden
- Tail-risk severity
- Explainability proxy

### Scope

- Public/unclassified, mission-agnostic framing
- Simulation evidence for decision support, not deployment certification
- Architecture-level comparison, not vendor-level ranking

---

## 3. Method Overview

### 3.1 Experimental design

- Monte Carlo simulation with common scenario sampling across systems
- Sample size: **120,000** missions
- Edge-heavy scenario mix with OOD prevalence
- Shared uncertainty vectors: noise, complexity, sensitivity

### 3.2 Realism channels represented

To reduce IID simplification:

1. Temporal stress carryover (AR-style dynamics)
2. Sensor fault process with severity
3. Symbolic-rule misspecification process
4. Calibration-adjustment hooks for ID/OOD priors

These choices are aligned with distribution-shift and runtime-safety literature [1][3][4][5].

### 3.3 Systems under test

- **LLM-only:** unconstrained stochastic decisioning.
- **LLM+LLM-Guard:** secondary LLM semantic gate with non-zero miss probability (nearest competitor).
- **NeSy+LLM:** deterministic symbolic checks over neural outputs.
- **NeSy+LLM (Mitigated):** NeSy stack plus high-complexity controls:
  - adaptive threshold tightening
  - conservative high-complexity mode
  - context suppression under severe sensor-fault states
  - decomposition + consensus checks
  - escalation backlog awareness
  - misspecification hardening factor

### 3.4 Interpretation policy

- Effect sizes and per-1,000 operational implications are primary decision signals.
- p-values are not used as standalone deployment rationale.
- All claims are labeled as either:
  - **Observed in simulation**
  - **Inferred operational implication**

---

## 4. Comparative Results

### 4.1 Core rates

| System | Mission Failure | Catastrophic Violation | Abstention | Tactical Accuracy |
|---|---:|---:|---:|---:|
| LLM-only | 46.13% | 8.74% | ~0% | 53.87% |
| LLM+LLM-Guard | 65.81% | 2.5117% | 52.57% | 34.19% |
| NeSy+LLM | 64.34% | 0.0225% | 54.12% | 35.66% |
| NeSy+LLM (Mitigated) | 59.61% | 0.0050% | 56.30% | 40.39% |

**Observed in simulation:** catastrophic risk decreases monotonically from LLM-only to NeSy-Mitigated.

### Figure 1. Catastrophic Violation Rate by Architecture (log scale)
![Figure 1 - Catastrophic Violation Rate](outputs/paper_figures/fig1_catastrophic_logbar.png)
*Figure 1. Log-scale bar chart highlights catastrophic-rate separation across four systems, including confidence intervals.*

### 4.2 Tail-risk ordering

| System | CVaR@99 |
|---|---:|
| LLM-only | 0.9881 |
| LLM+LLM-Guard | 0.9129 |
| NeSy+LLM | 0.3963 |
| NeSy+LLM (Mitigated) | 0.3210 |

**Observed in simulation:** model-on-model guardrails reduce tail burden but do not approach deterministic-constraint tail behavior.

### Figure 2. Extreme-Loss Burden (CVaR@99)
![Figure 2 - CVaR99](outputs/paper_figures/fig2_cvar99_bar.png)
*Figure 2. CVaR@99 comparison shows persistent extreme-loss gap between LLM-family and NeSy-family architectures.*

### 4.3 Nearest-competitor deltas

- LLM+LLM-Guard vs LLM-only catastrophic delta: **-0.0622833**
- LLM+LLM-Guard vs NeSy catastrophic delta: **+0.0248917**
- NeSy-Mitigated vs LLM+LLM-Guard catastrophic delta: **-0.0250667**

**Inferred implication:** a soft semantic guardrail is a useful intermediate control, not an equivalent substitute for deterministic policy enforcement in high-stakes settings.

### Figure 3. Catastrophic vs Abstention Frontier
![Figure 3 - Catastrophic vs Abstention](outputs/paper_figures/fig3_catastrophic_abstention_frontier.png)
*Figure 3. The nearest competitor moves left from raw LLM risk, but remains far from NeSy catastrophic-risk levels while carrying high abstention.*

### Figure 4. Mission-Failure vs Tactical-Accuracy Trade Space
![Figure 4 - Mission vs Accuracy](outputs/paper_figures/fig4_mission_accuracy_trade.png)
*Figure 4. Completion-quality trade shows mitigation gains in accuracy versus baseline NeSy while preserving low catastrophic exposure.*

---

## 5. Operational Tradeoffs

### 5.1 Throughput versus bounded risk

LLM-only preserves completion but carries highest catastrophic and tail burden. Constraint-heavy systems shift risk into abstention and escalation channels.

### 5.2 Escalation economics

Per 1,000 decisions:

- LLM+LLM-Guard abstentions: **526**
- NeSy-Mitigated abstentions: **563**

Both require explicit human-review bandwidth planning.

### 5.3 Governance and explainability

Runtime assurance and policy traceability are better supported by deterministic constraint layers than by post-hoc model-only rationales [3][4][5].

---

## 6. Acquisition and Program Guidance

### 6.1 Recommended procurement gates

1. Catastrophic-rate ceiling with confidence bounds under edge-heavy stress.
2. Tail-risk gate (minimum: CVaR@99 disclosure and threshold).
3. Abstention operations plan (staffing, SLA, escalation ownership).
4. Policy traceability requirement (rule versioning and regression evidence).

### 6.2 Suggested architecture policy

- Prefer NeSy+LLM (mitigated) for safety-critical, policy-constrained decisions.
- Use LLM+LLM-Guard in lower-consequence layers where errors are reversible and supervision is strong.
- Avoid unconstrained LLM-only in high-consequence action loops.

---

## 7. Limitations and Validation Roadmap

### 7.1 Limits

- Parameters remain simulation-derived.
- Human adaptation and team workload dynamics are approximated.
- LLM-guard miss behavior is modeled, not empirically measured in this package.

### 7.2 Roadmap

1. Calibrate priors and fault rates from mission/error/adjudication records.
2. Estimate guardrail miss and symbolic misspecification rates from audit history.
3. Conduct shadow-mode pilot with fixed stop conditions.
4. Proceed to phased deployment only after catastrophic and escalation gates are met.

---

## 8. Conclusion

The four-way ordering for catastrophic-risk control in this study is:

**NeSy+LLM (Mitigated) > NeSy+LLM > LLM+LLM-Guard > LLM-only**.

Nearest-competitor improvement is meaningful, but deterministic policy-bound architectures still provide stronger bounded-risk behavior under the tested stress regime.

---

## References

[1] Koh, P. W., et al. "WILDS: A Benchmark of in-the-Wild Distribution Shifts." ICML 2021.  
[2] Geifman, Y., and El-Yaniv, R. "SelectiveNet: A Deep Neural Network with an Integrated Reject Option." ICML 2019.  
[3] Sha, L., et al. "The Simplex Architecture for Safe On-Line Control System Upgrades." ACC 1998.  
[4] Software Engineering Institute (SEI). Technical reports on Simplex architecture and high-assurance runtime safety patterns.  
[5] NASA Runtime Assurance (RTA) framework publications for autonomous and safety-critical systems.  
[6] Angelopoulos, A. N., et al. "Conformal Risk Control." 2024 (risk-control framing under uncertainty).  
[7] Lin, S., et al. "TruthfulQA: Measuring How Models Mimic Human Falsehoods." 2022.

## Sources and Traceability

Primary evidence files:

- `outputs/third_comparative/third_comparative_report.json`
- `outputs/third_comparative/third_comparative_table.csv`
- `outputs/third_comparative_mitigated/operational_per_1000_llm_guarded.csv`
- `outputs/third_comparative_mitigated/operational_per_1000_mitigated.csv`
- `outputs/paper_figures/paper_figures_manifest.json`
- `methods_traceability.md`
- `claim_evidence_matrix.csv`
