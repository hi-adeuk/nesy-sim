# White Paper Draft

**Title:** Reliability Boundaries for Defense Decision Support: Four-Architecture Monte Carlo Comparison of LLM-Only, LLM+LLM-Guard, NeSy+LLM, and NeSy+LLM (Mitigated)

**Distribution:** Public / Unclassified  
**Audience:** Defense Executives and Program Managers  
**Positioning:** Decision-support study; not a field-performance benchmark.

## Executive Summary

This paper evaluates a defense-relevant architecture question: which AI stack best manages asymmetric downside risk under high uncertainty and constraints. We compare four approaches under identical simulated conditions: (1) LLM-only, (2) LLM with a second-LLM guardrail, (3) NeSy+LLM, and (4) NeSy+LLM with explicit high-complexity mitigation controls.

### Three executive decisions

1. **Acquisition default:** For safety-critical decision support, prioritize deterministic-constraint architectures over model-on-model guardrail stacks.
2. **Gate criteria:** Require catastrophic-rate ceilings, tail-risk thresholds, and abstention operations plans as deployment prerequisites.
3. **Program design:** Fund high-complexity mitigation as part of system design (adaptive gating, decomposition, redundancy, escalation capacity), not as an afterthought.

### Three quantified findings

1. **Nearest competitor improves over LLM-only but remains far riskier than NeSy families:** catastrophic rate falls from **8.74% (LLM-only)** to **2.5117% (LLM+LLM-Guard)**, but remains far above **0.0225% (NeSy)** and **0.0050% (NeSy-Mitigated)**.  
   **Observed in simulation.** Source: `outputs/third_comparative/third_comparative_report.json`.
2. **Best catastrophic control is NeSy-Mitigated:** catastrophic rate is **0.00005** vs **0.000225** for baseline NeSy and **0.0251167** for LLM+LLM-Guard.  
   **Observed in simulation.** Source: same report.
3. **Risk reduction carries abstention burden:** NeSy-Mitigated abstention is **56.30%** (about **563 per 1,000**), indicating explicit human escalation capacity is mandatory.  
   **Observed in simulation.** Sources: report and `outputs/third_comparative_mitigated/operational_per_1000_mitigated.csv`.

## 1. Problem Framing

Defense decision support is dominated by asymmetric loss: rare catastrophic errors can outweigh large volumes of ordinary correct decisions. Mean performance is insufficient as a deployment criterion when edge-case failure costs are mission-critical.

This study asks: **How do four practical architecture choices trade off catastrophic risk, abstention burden, and mission completion under edge-heavy uncertainty?**

## 2. Method Summary

- **Design:** Monte Carlo simulation with common scenario draws across all systems.
- **Sample:** 120,000 missions; edge-heavy regime with OOD prevalence.
- **Primary endpoint:** mission failure.
- **Secondary endpoints:** catastrophic violations, abstentions, tactical accuracy, explainability proxy.
- **Tail endpoint:** CVaR@99.

### Systems compared

1. **LLM-only:** unconstrained stochastic decisioning.
2. **LLM+LLM-Guard (nearest competitor):** a second LLM performs a semantic risk gate (soft rejection with non-zero miss probability).
3. **NeSy+LLM:** deterministic symbolic checks over neural outputs.
4. **NeSy+LLM (Mitigated):** NeSy stack plus high-complexity mitigations (adaptive thresholding, conservative mode, decomposition, consensus gate, context suppression, backlog-aware escalation, policy hardening).

## 3. Results

### 3.1 Core rates (n=120,000)

- **LLM-only**
  - Mission failure: 46.13%
  - Catastrophic: 8.74%
  - Abstention: ~0%
- **LLM+LLM-Guard**
  - Mission failure: 65.81%
  - Catastrophic: 2.5117%
  - Abstention: 52.57%
- **NeSy+LLM**
  - Mission failure: 64.34%
  - Catastrophic: 0.0225%
  - Abstention: 54.12%
- **NeSy+LLM (Mitigated)**
  - Mission failure: 59.61%
  - Catastrophic: 0.0050%
  - Abstention: 56.30%

### 3.2 Tail risk (CVaR@99)

- LLM-only: **0.9881**
- LLM+LLM-Guard: **0.9129**
- NeSy+LLM: **0.3963**
- NeSy+LLM (Mitigated): **0.3210**

**Observed in simulation:** model-on-model guardrails reduce but do not bound extreme-loss behavior to NeSy levels.

### 3.3 Nearest-competitor interpretation

- **Observed:** LLM+LLM-Guard lowers catastrophic rate by ~6.23 percentage points vs LLM-only.
- **Observed:** It remains ~2.49 percentage points higher catastrophic risk than baseline NeSy, and ~2.51 points above NeSy-Mitigated.
- **Inferred:** Soft semantic guardrails are useful but not equivalent to deterministic policy enforcement for high-stakes constraints.

## 4. Decision Implications

### 4.1 Procurement gates

1. Require catastrophic ceiling and confidence interval reporting under edge-heavy stress.
2. Require tail-risk threshold reporting (at minimum CVaR@99).
3. Require abstention-to-escalation staffing plan with SLA targets.

### 4.2 Architecture policy

- For high-consequence roles, prefer NeSy with explicit mitigation controls.
- Treat LLM+LLM-Guard as an intermediate control for less critical decision layers, not as equivalent replacement for deterministic constraint layers.

### 4.3 CONOPS impact

- Staff escalation pipelines for abstention-heavy modes.
- Maintain symbolic policy governance lifecycle (versioning, audits, regression testing).
- Use risk-tiered operating modes for complexity spikes.

## 5. Limitations and Validation Roadmap

### Current limitations

- Parameterization is still model-derived and only partially calibration-ready.
- Operator adaptation and throughput effects are simplified.
- LLM-guard behavior is simulated; real guardrail model quality may vary materially.

### Roadmap

1. Calibrate priors and fault rates from mission logs and adjudication data.
2. Calibrate symbolic misspecification and guardrail miss rates from audit history.
3. Run shadow-mode pilots with pre-defined stop criteria and escalation metrics.
4. Deploy progressively with quarterly recertification against catastrophic and tail-risk gates.

## 6. Conclusion

The four-way comparison indicates a clear ordering for catastrophic-risk control in this setup:

**NeSy+LLM (Mitigated) > NeSy+LLM > LLM+LLM-Guard > LLM-only.**

For defense decision support, the governing criterion should be bounded downside risk under complexity, not average-case throughput. The nearest competitor (LLM+LLM-Guard) materially improves over unconstrained LLMs, but does not close the safety gap to deterministic constraint architectures.

## Exhibit References

- Comparative rates and deltas: `outputs/third_comparative/third_comparative_report.json`
- Comparative table: `outputs/third_comparative/third_comparative_table.csv`
- Per-1000 (LLM+LLM-Guard): `outputs/third_comparative_mitigated/operational_per_1000_llm_guarded.csv`
- Per-1000 (NeSy-Mitigated): `outputs/third_comparative_mitigated/operational_per_1000_mitigated.csv`
- Figure bundle (from shared pipeline): `outputs/third_comparative_mitigated/figures_manifest.json`

## Appendix: References (abbrev.)

1. WILDS (ICML 2021) distribution-shift benchmarking.
2. SelectiveNet (ICML 2019) reject-option modeling.
3. Simplex architecture (ACC 1998), SEI, and NASA RTA safety patterns.
4. Conformal risk-control literature.
5. TruthfulQA benchmark family.
