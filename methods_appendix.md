# Methods Appendix and Table Notes

## A. Simulation Specification (Public Summary)

- Objective: compare stochastic LLM-only decisioning with NeSy+LLM bounded-risk decisioning.
- Endpoint hierarchy:
  - Primary: mission failure.
  - Secondary: catastrophic violations, abstentions, tactical accuracy, explainability proxy.
  - Tail: VaR/CVaR and CCDF.
- Scenario regime: edge-heavy OOD mix with temporal stress and fault processes.
- Sample size: 120,000 missions.

## B. Realism Mechanisms Included

1. Temporal stress carryover (AR dynamics).
2. Sensor faults with severity.
3. Symbolic-rule misspecification and low-probability leakage.
4. Calibration adjustment hooks for ID/OOD prior shifting.

## C. Table Notes

### Table A: Operational per 1,000
Source: `outputs/realism_plus/operational_per_1000.csv`
- Values are rounded counts from probability rates.
- NeSy catastrophic count rounds to zero at this scale; precision values are retained in `table_pack.csv` from metrics JSON.

### Table B: Tail Quantiles
Source: `outputs/realism_plus/tail_quantiles.csv`
- VaR is quantile threshold.
- CVaR is conditional mean above threshold.
- Loss scale is simulation-defined and intended for relative comparison between architectures.

### Table C: Claim Evidence Matrix
Source: `claim_evidence_matrix.csv`
- Each claim includes evidence anchor, effect size, and explicit limitation note.

## D. Interpretation Rules

- Use effect sizes and operational counts as primary decision signals.
- Do not use p-values as standalone deployment rationale.
- Separate observed simulation outputs from inferred policy implications.
