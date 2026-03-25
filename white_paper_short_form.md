# Executive Brief: Four-Way Reliability Comparison for Defense AI Decision Support

**Distribution:** Public / Unclassified  
**Audience:** Defense Executives and Program Managers  
**Use:** Acquisition and deployment decision brief

## Decision in One Line

For high-consequence decision support, deterministic NeSy architectures (especially with high-complexity mitigations) deliver the strongest catastrophic-risk control in this study; LLM+LLM-Guard improves over raw LLM but remains a higher-risk profile.

## What We Compared (n=120,000)

- LLM-only
- LLM+LLM-Guard (nearest competitor)
- NeSy+LLM
- NeSy+LLM (Mitigated)

## Headline Outcomes

### Catastrophic violation rate

- LLM-only: **8.74%**
- LLM+LLM-Guard: **2.5117%**
- NeSy+LLM: **0.0225%**
- NeSy+LLM (Mitigated): **0.0050%**

### Tail severity (CVaR@99)

- LLM-only: **0.9881**
- LLM+LLM-Guard: **0.9129**
- NeSy+LLM: **0.3963**
- NeSy+LLM (Mitigated): **0.3210**

### Abstention burden (per 1,000 decisions)

- LLM+LLM-Guard: **526**
- NeSy+LLM (Mitigated): **563**

## What This Means for Program Decisions

1. **Architecture:** Choose NeSy-based stacks for policy-constrained, safety-critical workflows.
2. **Procurement gates:** Require catastrophic-rate, CVaR@99, and abstention-capacity evidence.
3. **Operations:** Fund escalation staffing and rule governance as core deployment requirements.

## Nearest Competitor Assessment

- LLM+LLM-Guard reduces catastrophic risk substantially versus LLM-only.
- It still does not approach NeSy catastrophic or tail-risk levels in this run.
- Treat it as a partial control layer, not an equivalent substitute for deterministic guardrails.

## Recommended Next Step

Proceed with NeSy+LLM (Mitigated) as the lead candidate for pilot planning, with explicit calibration and shadow-mode validation gates before deployment.

## Evidence Files

- `outputs/third_comparative/third_comparative_report.json`
- `outputs/third_comparative/third_comparative_table.csv`
- `outputs/third_comparative_mitigated/operational_per_1000_llm_guarded.csv`
- `outputs/third_comparative_mitigated/operational_per_1000_mitigated.csv`

