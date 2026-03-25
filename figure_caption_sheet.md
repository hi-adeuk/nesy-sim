# Figure Caption Sheet

## Figure 1: Failure Distribution Overlay
**File:** `outputs/realism_plus/figures/failure_distribution_overlay.png`  
This figure compares modeled loss-score distributions for LLM-only and NeSy+LLM. The LLM curve retains materially heavier high-loss mass, while the NeSy+LLM curve is truncated due to deterministic guardrails and fail-safe abstention behavior.

## Figure 2: Reliability vs Constraint Complexity
**File:** `outputs/realism_plus/figures/reliability_vs_complexity.png`  
Reliability floor (1 - mission failure) is shown across complexity bands. The NeSy+LLM curve declines sharply at high complexity due to conservative abstention, while LLM-only preserves more completion but with higher catastrophic exposure.

## Figure 3: Catastrophic vs Abstention Frontier
**File:** `outputs/realism_plus/figures/catastrophic_vs_abstention_frontier.png`  
The frontier visualizes the central governance tradeoff: LLM-only sits at high catastrophic and low abstention; NeSy+LLM sits at near-zero catastrophic and high abstention. This supports operating-model decisions on escalation capacity.

## Figure 4: Tail Exceedance (CCDF)
**File:** `outputs/realism_plus/figures/ccdf_tail_exceedance.png`  
The exceedance plot shows probability of loss exceeding threshold values. LLM-only maintains substantially higher exceedance probabilities in the upper tail, while NeSy+LLM decays rapidly, indicating bounded extreme-loss behavior in this simulation.
