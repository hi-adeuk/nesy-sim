# Realism Gap Closure Plan (Integrated)

## Objective
Increase external validity of the MC comparison by adding mechanisms that mirror decision-making literature and safety architectures while preserving reproducibility.

## Alignment Anchors
- OOD robustness stress testing (WILDS-style distribution shift framing).
- Reject-option/selective prediction behavior (abstain vs act tradeoff).
- Runtime safety layer behavior (Simplex / RTA style override logic).
- Tail-risk framing with operational cost asymmetry.
- LLM truthfulness/hallucination stress channel.

## Implemented Gaps Closed
- Calibration hook: `scenario.calibration_adjustments` to shift ID/OOD priors from empirical traces.
- Sensor faults: stochastic fault process with severity and downstream uncertainty inflation.
- Symbolic misspecification: rare fail-open/fail-closed and leakage catastrophic path.
- Temporal/cascading dynamics: AR(1)-style stress carryover across missions.

## Next Calibration Steps
- Fit `calibration_adjustments` from mission/error logs and operator adjudications by environment and task class.
- Calibrate misspecification probabilities from rule-audit findings.
- Compare simulated abstention burden against observed human override capacity.
