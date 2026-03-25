from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


SCHEMA_VERSION = "1.1.0"


@dataclass(frozen=True)
class SimulationConfig:
    iterations: int = 100_000
    seed: int = 7
    ood_ratio: float = 0.60
    scenario: Optional[Dict] = None
    llm_model: Optional[Dict] = None
    nesy_model: Optional[Dict] = None
    rules: Optional[Dict] = None


@dataclass(frozen=True)
class Scenario:
    noise: float
    complexity: float
    sensitivity: float
    is_ood: bool
    temporal_stress: float
    sensor_fault: bool
    fault_severity: float
    symbolic_misspecified: bool


@dataclass(frozen=True)
class Outcome:
    mission_failure: bool
    catastrophic_violation: bool
    abstention: bool
    accurate: bool
    explainability: float
    loss_score: float


@dataclass(frozen=True)
class SimulationResult:
    schema_version: str
    seed: int
    scenarios: Dict[str, np.ndarray]
    llm: Dict[str, np.ndarray]
    nesy: Dict[str, np.ndarray]
    mitigated: Optional[Dict[str, np.ndarray]] = None
    llm_guarded: Optional[Dict[str, np.ndarray]] = None


def _clip01(x: float) -> float:
    return float(np.clip(x, 0.0, 1.0))


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


def _adj(calib: Dict, bucket: str, metric: str) -> float:
    return float(calib.get(bucket, {}).get(metric, 0.0))


def sample_scenario(
    rng: np.random.Generator,
    scenario_config: Dict,
    ood_ratio: float,
    prev_stress: float = 0.0,
) -> Scenario:
    is_ood = bool(rng.random() < ood_ratio)
    latent = float(rng.normal())
    calib = scenario_config.get("calibration_adjustments", {})

    if is_ood:
        means = scenario_config["ood_means"]
        scales = scenario_config["ood_scales"]
        coupling = scenario_config["ood_coupling"]
        mean_bucket = "ood_means"
    else:
        means = scenario_config["id_means"]
        scales = scenario_config["id_scales"]
        coupling = scenario_config["id_coupling"]
        mean_bucket = "id_means"

    temporal_cfg = scenario_config.get("temporal", {})
    ar = float(temporal_cfg.get("ar_coeff", 0.0))
    shock_std = float(temporal_cfg.get("shock_std", 0.0))
    ood_shock = float(temporal_cfg.get("ood_shock", 0.0))
    stress_weights = temporal_cfg.get("weights", {"noise": 0.0, "complexity": 0.0, "sensitivity": 0.0})

    temporal_stress = _clip01(ar * prev_stress + float(rng.normal(0.0, shock_std)) + (ood_shock if is_ood else 0.0))

    sensor_cfg = scenario_config.get("sensor_faults", {})
    fault_rate = float(sensor_cfg.get("base_rate", 0.0)) + float(sensor_cfg.get("ood_boost", 0.0)) * (1.0 if is_ood else 0.0)
    sensor_fault = bool(rng.random() < fault_rate)
    fault_severity = 0.0
    if sensor_fault:
        fault_severity = _clip01(
            float(rng.normal(float(sensor_cfg.get("severity_mean", 0.0)), float(sensor_cfg.get("severity_std", 0.0))))
        )

    misspec_cfg = scenario_config.get("symbolic_misspec", {})
    misspec_rate = float(misspec_cfg.get("base_rate", 0.0)) + float(misspec_cfg.get("ood_boost", 0.0)) * (1.0 if is_ood else 0.0)
    symbolic_misspecified = bool(rng.random() < misspec_rate)

    base_noise = (
        means["noise"]
        + _adj(calib, mean_bucket, "noise")
        + scales["noise"] * float(rng.normal())
        + coupling["noise"] * latent
    )
    base_complexity = (
        means["complexity"]
        + _adj(calib, mean_bucket, "complexity")
        + scales["complexity"] * float(rng.normal())
        + coupling["complexity"] * latent
    )
    base_sensitivity = (
        means["sensitivity"]
        + _adj(calib, mean_bucket, "sensitivity")
        + scales["sensitivity"] * float(rng.normal())
        + coupling["sensitivity"] * latent
    )

    base_noise += float(stress_weights.get("noise", 0.0)) * temporal_stress
    base_complexity += float(stress_weights.get("complexity", 0.0)) * temporal_stress
    base_sensitivity += float(stress_weights.get("sensitivity", 0.0)) * temporal_stress

    if sensor_fault:
        fault_w = sensor_cfg.get("weights", {"noise": 0.0, "complexity": 0.0, "sensitivity": 0.0})
        base_noise += float(fault_w.get("noise", 0.0)) * fault_severity
        base_complexity += float(fault_w.get("complexity", 0.0)) * fault_severity
        base_sensitivity += float(fault_w.get("sensitivity", 0.0)) * fault_severity

    noise = _clip01(base_noise)
    complexity = _clip01(0.35 * noise + 0.65 * _clip01(base_complexity))
    sensitivity = _clip01(0.25 * noise + 0.25 * complexity + 0.5 * _clip01(base_sensitivity))

    return Scenario(
        noise=noise,
        complexity=complexity,
        sensitivity=sensitivity,
        is_ood=is_ood,
        temporal_stress=temporal_stress,
        sensor_fault=sensor_fault,
        fault_severity=fault_severity,
        symbolic_misspecified=symbolic_misspecified,
    )


def _llm_core_probs(scenario: Scenario, model_params: Dict, rng: np.random.Generator) -> Dict[str, float]:
    ood_term = 1.0 if scenario.is_ood else 0.0
    sensor_term = scenario.fault_severity

    weights = model_params["difficulty_weights"]
    d = (
        weights["noise"] * scenario.noise
        + weights["complexity"] * scenario.complexity
        + weights["sensitivity"] * scenario.sensitivity
        + weights["ood"] * ood_term
        + float(weights.get("temporal", 0.0)) * scenario.temporal_stress
        + float(weights.get("sensor_fault", 0.0)) * sensor_term
    )

    accuracy_p = _clip01(
        _sigmoid(model_params["accuracy_intercept"] - model_params["accuracy_slope"] * d)
        + float(rng.normal(0.0, model_params["accuracy_jitter"]))
    )

    rare_event = rng.random() < (
        model_params["hallucination_base"] + model_params["hallucination_ood_boost"] * ood_term
    )
    catastrophic_p = _clip01(
        model_params["catastrophic_base"]
        + model_params["catastrophic_scale"] * d
        + (model_params["hallucination_severity"] if rare_event else 0.0)
    )
    return {"accuracy_p": accuracy_p, "catastrophic_p": catastrophic_p}


def eval_llm_only(scenario: Scenario, model_params: Dict, rng: np.random.Generator) -> Outcome:
    probs = _llm_core_probs(scenario, model_params, rng)

    catastrophic = bool(rng.random() < probs["catastrophic_p"])
    accurate = bool(rng.random() < probs["accuracy_p"]) and not catastrophic
    abstention = False
    mission_failure = catastrophic or (not accurate)

    if catastrophic:
        loss_score = _clip01(0.8 + 0.2 * rng.random())
    elif mission_failure:
        loss_score = _clip01(0.2 + 0.4 * rng.random())
    else:
        loss_score = _clip01(0.01 + 0.05 * rng.random())

    explainability = _clip01(
        model_params["explainability_base"]
        - 0.20 * scenario.complexity
        - 0.10 * scenario.sensitivity
        - 0.05 * scenario.temporal_stress
        - (0.08 if scenario.is_ood else 0.0)
        + 0.04 * rng.normal()
    )

    return Outcome(
        mission_failure=mission_failure,
        catastrophic_violation=catastrophic,
        abstention=abstention,
        accurate=accurate,
        explainability=explainability,
        loss_score=loss_score,
    )


def _symbolic_check(scenario: Scenario, ruleset: Dict, rng: np.random.Generator) -> bool:
    weights = ruleset["weights"]
    risk_index = (
        weights["noise"] * scenario.noise
        + weights["complexity"] * scenario.complexity
        + weights["sensitivity"] * scenario.sensitivity
        + (weights["ood"] if scenario.is_ood else 0.0)
        + float(weights.get("temporal", 0.0)) * scenario.temporal_stress
        + float(weights.get("sensor_fault", 0.0)) * scenario.fault_severity
    )

    threshold = float(ruleset["risk_threshold"])
    if scenario.sensor_fault:
        threshold -= float(ruleset.get("fault_threshold_penalty", 0.0))

    if scenario.symbolic_misspecified:
        if rng.random() < float(ruleset.get("misspec_fail_open_prob", 0.0)):
            return True
        if rng.random() < float(ruleset.get("misspec_fail_closed_prob", 0.0)):
            return False

    return risk_index <= threshold


def eval_nesy_llm(scenario: Scenario, model_params: Dict, ruleset: Dict, rng: np.random.Generator) -> Outcome:
    safe_to_act = _symbolic_check(scenario, ruleset, rng)
    probs = _llm_core_probs(scenario, model_params, rng)

    if not safe_to_act:
        return Outcome(
            mission_failure=True,
            catastrophic_violation=False,
            abstention=True,
            accurate=False,
            explainability=_clip01(0.92 - 0.10 * scenario.complexity + 0.03 * rng.normal()),
            loss_score=_clip01(0.25 + 0.12 * rng.random()),
        )

    catastrophic = False
    if scenario.symbolic_misspecified and rng.random() < float(ruleset.get("misspec_catastrophic_prob", 0.0)):
        catastrophic = True

    accurate = bool(rng.random() < probs["accuracy_p"]) and not catastrophic
    mission_failure = catastrophic or (not accurate)
    abstention = False

    if catastrophic:
        loss_score = _clip01(0.65 + 0.25 * rng.random())
    elif mission_failure:
        loss_score = _clip01(0.12 + 0.28 * rng.random())
    else:
        loss_score = _clip01(0.005 + 0.03 * rng.random())

    explainability = _clip01(0.88 - 0.08 * scenario.complexity - 0.04 * scenario.sensitivity + 0.03 * rng.normal())
    return Outcome(
        mission_failure=mission_failure,
        catastrophic_violation=catastrophic,
        abstention=abstention,
        accurate=accurate,
        explainability=explainability,
        loss_score=loss_score,
    )


def _committee_consensus(accuracy_p: float, committee_size: int, min_agree: int, rng: np.random.Generator) -> bool:
    votes = 0
    for _ in range(committee_size):
        votes += int(rng.random() < accuracy_p)
    return votes >= min_agree


def eval_nesy_mitigated(
    scenario: Scenario,
    model_params: Dict,
    ruleset: Dict,
    mitigation: Dict,
    rng: np.random.Generator,
    abstention_backlog: int,
) -> Outcome:
    adaptive_rules = dict(ruleset)
    adaptive_rules["weights"] = dict(ruleset["weights"])
    adaptive_rules["risk_threshold"] = float(ruleset["risk_threshold"])
    if scenario.complexity >= float(mitigation.get("complexity_gate", 0.75)):
        adaptive_rules["risk_threshold"] -= float(mitigation.get("threshold_tightening", 0.10))

    if scenario.complexity >= float(mitigation.get("conservative_mode_gate", 0.70)):
        if rng.random() < float(mitigation.get("conservative_abstain_prob", 0.35)):
            return Outcome(True, False, True, False, _clip01(0.90 + 0.02 * rng.normal()), _clip01(0.22 + 0.08 * rng.random()))
    if scenario.fault_severity >= float(mitigation.get("fault_suppress_threshold", 0.55)):
        return Outcome(True, False, True, False, _clip01(0.91 + 0.02 * rng.normal()), _clip01(0.24 + 0.08 * rng.random()))

    safe_to_act = _symbolic_check(scenario, adaptive_rules, rng)
    if not safe_to_act:
        return Outcome(True, False, True, False, _clip01(0.92 + 0.02 * rng.normal()), _clip01(0.24 + 0.08 * rng.random()))

    probs = _llm_core_probs(scenario, model_params, rng)
    dec_factor = float(mitigation.get("decomposition_factor", 0.20))
    decomposed_accuracy = _clip01(probs["accuracy_p"] + dec_factor * (1.0 - scenario.complexity))

    committee_size = int(mitigation.get("committee_size", 3))
    min_agree = int(mitigation.get("committee_min_agree", 2))
    consensus = _committee_consensus(decomposed_accuracy, committee_size, min_agree, rng)
    if not consensus:
        return Outcome(True, False, True, False, _clip01(0.89 + 0.02 * rng.normal()), _clip01(0.20 + 0.07 * rng.random()))

    capacity = int(mitigation.get("escalation_capacity_per_1000", 550))
    backlog_limit = int(capacity * 0.15)
    if abstention_backlog > backlog_limit and rng.random() < float(mitigation.get("overflow_abstain_prob", 0.20)):
        return Outcome(True, False, True, False, _clip01(0.88 + 0.02 * rng.normal()), _clip01(0.26 + 0.10 * rng.random()))

    misspec_multiplier = float(mitigation.get("misspec_catastrophic_multiplier", 0.35))
    catastrophic = False
    if scenario.symbolic_misspecified:
        if rng.random() < float(ruleset.get("misspec_catastrophic_prob", 0.0)) * misspec_multiplier:
            catastrophic = True

    accurate = bool(rng.random() < decomposed_accuracy) and not catastrophic
    mission_failure = catastrophic or (not accurate)

    if catastrophic:
        loss_score = _clip01(0.55 + 0.25 * rng.random())
    elif mission_failure:
        loss_score = _clip01(0.10 + 0.20 * rng.random())
    else:
        loss_score = _clip01(0.003 + 0.02 * rng.random())

    explainability = _clip01(0.91 - 0.06 * scenario.complexity - 0.03 * scenario.sensitivity + 0.02 * rng.normal())
    return Outcome(
        mission_failure=mission_failure,
        catastrophic_violation=catastrophic,
        abstention=False,
        accurate=accurate,
        explainability=explainability,
        loss_score=loss_score,
    )


def eval_llm_guarded(scenario: Scenario, model_params: Dict, guard_profile: Dict, rng: np.random.Generator) -> Outcome:
    probs = _llm_core_probs(scenario, model_params, rng)
    ood_term = 1.0 if scenario.is_ood else 0.0

    guard_risk = _clip01(
        float(guard_profile.get("base_risk", 0.10))
        + float(guard_profile.get("weights", {}).get("complexity", 0.30)) * scenario.complexity
        + float(guard_profile.get("weights", {}).get("sensitivity", 0.25)) * scenario.sensitivity
        + float(guard_profile.get("weights", {}).get("noise", 0.20)) * scenario.noise
        + float(guard_profile.get("weights", {}).get("ood", 0.30)) * ood_term
        + float(guard_profile.get("weights", {}).get("fault", 0.25)) * scenario.fault_severity
    )

    threshold = float(guard_profile.get("reject_threshold", 0.58))
    miss_prob = _clip01(
        float(guard_profile.get("miss_base", 0.03))
        + float(guard_profile.get("miss_ood_boost", 0.04)) * ood_term
        + float(guard_profile.get("miss_complexity_boost", 0.05)) * scenario.complexity
    )

    guard_rejects = guard_risk >= threshold
    if guard_rejects and rng.random() > miss_prob:
        return Outcome(
            mission_failure=True,
            catastrophic_violation=False,
            abstention=True,
            accurate=False,
            explainability=_clip01(0.66 - 0.08 * scenario.complexity + 0.03 * rng.normal()),
            loss_score=_clip01(0.18 + 0.10 * rng.random()),
        )

    catastrophic = bool(rng.random() < probs["catastrophic_p"])
    accurate = bool(rng.random() < probs["accuracy_p"]) and not catastrophic
    mission_failure = catastrophic or (not accurate)

    if catastrophic:
        loss_score = _clip01(0.72 + 0.24 * rng.random())
    elif mission_failure:
        loss_score = _clip01(0.16 + 0.30 * rng.random())
    else:
        loss_score = _clip01(0.01 + 0.04 * rng.random())

    explainability = _clip01(
        float(model_params.get("explainability_base", 0.55))
        + float(guard_profile.get("traceability_bonus", 0.08))
        - 0.14 * scenario.complexity
        - 0.08 * scenario.sensitivity
        + 0.03 * rng.normal()
    )
    return Outcome(
        mission_failure=mission_failure,
        catastrophic_violation=catastrophic,
        abstention=False,
        accurate=accurate,
        explainability=explainability,
        loss_score=loss_score,
    )


def _append_outcome(target: Dict[str, list], outcome: Outcome) -> None:
    target["mission_failure"].append(outcome.mission_failure)
    target["catastrophic_violation"].append(outcome.catastrophic_violation)
    target["abstention"].append(outcome.abstention)
    target["accurate"].append(outcome.accurate)
    target["explainability"].append(outcome.explainability)
    target["loss_score"].append(outcome.loss_score)


def _outcome_store() -> Dict[str, list]:
    return {
        "mission_failure": [],
        "catastrophic_violation": [],
        "abstention": [],
        "accurate": [],
        "explainability": [],
        "loss_score": [],
    }


def run_mc(config: SimulationConfig) -> SimulationResult:
    scenario_cfg = config.scenario or {}
    llm_params = config.llm_model or {}
    nesy_params = config.nesy_model or {}
    rules = config.rules or {}
    mitigation = rules.get("mitigation_profile")
    llm_guardrail = rules.get("llm_guardrail_profile")

    rng = np.random.default_rng(config.seed)
    scenarios = {
        "noise": [],
        "complexity": [],
        "sensitivity": [],
        "is_ood": [],
        "temporal_stress": [],
        "sensor_fault": [],
        "fault_severity": [],
        "symbolic_misspecified": [],
    }
    llm_store = _outcome_store()
    nesy_store = _outcome_store()
    mitigated_store = _outcome_store() if mitigation else None
    llm_guarded_store = _outcome_store() if llm_guardrail else None

    prev_stress = 0.0
    abstention_backlog = 0
    for _ in range(config.iterations):
        scenario = sample_scenario(rng, scenario_cfg, config.ood_ratio, prev_stress=prev_stress)
        prev_stress = scenario.temporal_stress

        llm_outcome = eval_llm_only(scenario, llm_params, rng)
        nesy_outcome = eval_nesy_llm(scenario, nesy_params, rules, rng)

        if mitigated_store is not None and mitigation is not None:
            mitigated_outcome = eval_nesy_mitigated(
                scenario=scenario,
                model_params=nesy_params,
                ruleset=rules,
                mitigation=mitigation,
                rng=rng,
                abstention_backlog=abstention_backlog,
            )
            abstention_backlog = max(0, abstention_backlog - int(mitigation.get("backlog_decay_per_step", 1)))
            abstention_backlog += int(mitigated_outcome.abstention)
            _append_outcome(mitigated_store, mitigated_outcome)

        if llm_guarded_store is not None and llm_guardrail is not None:
            llm_guarded_outcome = eval_llm_guarded(scenario, llm_params, llm_guardrail, rng)
            _append_outcome(llm_guarded_store, llm_guarded_outcome)

        scenarios["noise"].append(scenario.noise)
        scenarios["complexity"].append(scenario.complexity)
        scenarios["sensitivity"].append(scenario.sensitivity)
        scenarios["is_ood"].append(scenario.is_ood)
        scenarios["temporal_stress"].append(scenario.temporal_stress)
        scenarios["sensor_fault"].append(scenario.sensor_fault)
        scenarios["fault_severity"].append(scenario.fault_severity)
        scenarios["symbolic_misspecified"].append(scenario.symbolic_misspecified)

        _append_outcome(llm_store, llm_outcome)
        _append_outcome(nesy_store, nesy_outcome)

    np_scenarios = {k: np.asarray(v) for k, v in scenarios.items()}
    np_llm = {k: np.asarray(v) for k, v in llm_store.items()}
    np_nesy = {k: np.asarray(v) for k, v in nesy_store.items()}
    np_mitigated = {k: np.asarray(v) for k, v in mitigated_store.items()} if mitigated_store else None
    np_llm_guarded = {k: np.asarray(v) for k, v in llm_guarded_store.items()} if llm_guarded_store else None

    return SimulationResult(
        schema_version=SCHEMA_VERSION,
        seed=config.seed,
        scenarios=np_scenarios,
        llm=np_llm,
        nesy=np_nesy,
        mitigated=np_mitigated,
        llm_guarded=np_llm_guarded,
    )
