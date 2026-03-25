# Methods Traceability

## Purpose
Trace all white-paper claims to the latest four-way comparative artifacts.

## Core Artifact Set
- `outputs/third_comparative/third_comparative_report.json`
- `outputs/third_comparative/third_comparative_table.csv`
- `outputs/third_comparative_mitigated/operational_per_1000.csv`
- `outputs/third_comparative_mitigated/operational_per_1000_mitigated.csv`
- `outputs/third_comparative_mitigated/operational_per_1000_llm_guarded.csv`
- `outputs/third_comparative_mitigated/figures_manifest.json`

## Simulation Inputs
- Config: `configs/third_comparative_mitigated.json`
- Iterations: `120000`
- Seed: `41`
- Schema version: `1.1.0`

## Model Components
- Engine: `simulate.py`
- Comparative reporter: `run_third_comparative.py`
- Artifact pipeline: `run_artifacts.py`

## Reproduction Commands
- `py run_artifacts.py --config configs/third_comparative_mitigated.json --out outputs/third_comparative_mitigated`
- `py run_third_comparative.py --config configs/third_comparative_mitigated.json --out outputs/third_comparative`

## Document Deliverables
- Manuscript: `white_paper_draft.md`
- Claim map: `claim_evidence_matrix.csv`

## Validation Checklist
- Numeric consistency: all headline numbers in manuscript match `third_comparative_report.json`.
- Comparative completeness: all four systems represented (LLM, LLM+LLM-Guard, NeSy, NeSy-Mitigated).
- Positioning guardrail: manuscript states decision-support (non-benchmark) posture.
- Public-release guardrail: mission-agnostic framing with source-linked evidence.
