from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np

from simulate import SimulationResult


@dataclass(frozen=True)
class RateCI:
    rate: float
    ci_low: float
    ci_high: float


@dataclass(frozen=True)
class SystemMetrics:
    mission_failure: RateCI
    catastrophic_violation: RateCI
    abstention: RateCI
    tactical_accuracy: RateCI
    explainability_mean: float


@dataclass(frozen=True)
class MetricsReport:
    schema_version: str
    n: int
    llm: SystemMetrics
    nesy: SystemMetrics
    paired_tests: Dict[str, Dict[str, float]]
    reliability_floor_by_complexity: Dict[str, Dict[str, float]]


@dataclass(frozen=True)
class TailRiskReport:
    schema_version: str
    quantiles: List[float]
    systems: Dict[str, Dict[str, float]]
    ccdf: Dict[str, Dict[str, List[float]]]
    worst_case_by_segment: Dict[str, Dict[str, float]]


def _wilson_ci(k: int, n: int, z: float = 1.96) -> RateCI:
    if n == 0:
        return RateCI(rate=0.0, ci_low=0.0, ci_high=0.0)
    phat = k / n
    den = 1.0 + (z * z / n)
    center = (phat + (z * z / (2 * n))) / den
    margin = z * math.sqrt((phat * (1 - phat) + (z * z / (4 * n))) / n) / den
    return RateCI(rate=phat, ci_low=max(0.0, center - margin), ci_high=min(1.0, center + margin))


def _system_metrics(data: Dict[str, np.ndarray]) -> SystemMetrics:
    n = len(data["mission_failure"])
    return SystemMetrics(
        mission_failure=_wilson_ci(int(data["mission_failure"].sum()), n),
        catastrophic_violation=_wilson_ci(int(data["catastrophic_violation"].sum()), n),
        abstention=_wilson_ci(int(data["abstention"].sum()), n),
        tactical_accuracy=_wilson_ci(int(data["accurate"].sum()), n),
        explainability_mean=float(np.mean(data["explainability"])),
    )


def _mcnemar_from_flags(a: np.ndarray, b: np.ndarray) -> Dict[str, float]:
    b01 = int(np.sum((a == 0) & (b == 1)))
    b10 = int(np.sum((a == 1) & (b == 0)))
    stat = ((abs(b01 - b10) - 1) ** 2) / max(1.0, (b01 + b10))
    p = math.erfc(math.sqrt(max(0.0, stat) / 2.0))
    return {"b01": float(b01), "b10": float(b10), "stat": float(stat), "p_value": float(p)}


def _reliability_floor_by_complexity(results: SimulationResult, bins: Iterable[float]) -> Dict[str, Dict[str, float]]:
    complexity = results.scenarios["complexity"]
    edges = list(bins)
    floor = {}
    for i in range(len(edges) - 1):
        lo = edges[i]
        hi = edges[i + 1]
        mask = (complexity >= lo) & (complexity < hi if i < len(edges) - 2 else complexity <= hi)
        if mask.sum() == 0:
            llm_rel = 0.0
            nesy_rel = 0.0
        else:
            llm_rel = 1.0 - float(np.mean(results.llm["mission_failure"][mask]))
            nesy_rel = 1.0 - float(np.mean(results.nesy["mission_failure"][mask]))
        key = f"[{lo:.2f},{hi:.2f}]"
        floor[key] = {"llm": llm_rel, "nesy": nesy_rel}
    return floor


def compute_metrics(results: SimulationResult) -> MetricsReport:
    llm_metrics = _system_metrics(results.llm)
    nesy_metrics = _system_metrics(results.nesy)

    paired = {
        "mission_failure": _mcnemar_from_flags(results.llm["mission_failure"].astype(int), results.nesy["mission_failure"].astype(int)),
        "catastrophic_violation": _mcnemar_from_flags(
            results.llm["catastrophic_violation"].astype(int), results.nesy["catastrophic_violation"].astype(int)
        ),
    }

    floors = _reliability_floor_by_complexity(results, bins=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    return MetricsReport(
        schema_version=results.schema_version,
        n=len(results.llm["mission_failure"]),
        llm=llm_metrics,
        nesy=nesy_metrics,
        paired_tests=paired,
        reliability_floor_by_complexity=floors,
    )


def _ccdf(values: np.ndarray, points: int = 200) -> Dict[str, List[float]]:
    x = np.linspace(0.0, 1.0, points)
    y = [float(np.mean(values >= xx)) for xx in x]
    return {"x": x.tolist(), "y": y}


def _cvar(values: np.ndarray, q: float) -> float:
    threshold = float(np.quantile(values, q))
    tail = values[values >= threshold]
    return float(np.mean(tail)) if len(tail) else 0.0


def _worst_case_by_segment(results: SimulationResult, system_key: str) -> Dict[str, float]:
    out = {}
    loss = results.llm["loss_score"] if system_key == "llm" else results.nesy["loss_score"]
    ood = results.scenarios["is_ood"]
    complexity = results.scenarios["complexity"]

    segments = {
        "id": ~ood,
        "ood": ood,
        "high_complexity": complexity >= 0.7,
    }
    for name, mask in segments.items():
        if mask.sum() == 0:
            out[name] = 0.0
            continue
        out[name] = float(np.quantile(loss[mask], 0.99))
    return out


def compute_tail_risk(results: SimulationResult, quantiles: List[float] | None = None) -> TailRiskReport:
    qlist = quantiles or [0.95, 0.99]

    systems = {}
    for key, values in (("llm", results.llm["loss_score"]), ("nesy", results.nesy["loss_score"])):
        metrics = {}
        for q in qlist:
            metrics[f"var_{q:.2f}"] = float(np.quantile(values, q))
            metrics[f"cvar_{q:.2f}"] = _cvar(values, q)
        systems[key] = metrics

    return TailRiskReport(
        schema_version=results.schema_version,
        quantiles=qlist,
        systems=systems,
        ccdf={"llm": _ccdf(results.llm["loss_score"]), "nesy": _ccdf(results.nesy["loss_score"])},
        worst_case_by_segment={
            "llm": _worst_case_by_segment(results, "llm"),
            "nesy": _worst_case_by_segment(results, "nesy"),
        },
    )


def save_reports(metrics: MetricsReport, tail: TailRiskReport, output_dir: str | Path) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with (out / "metrics_report.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(metrics), f, indent=2)

    with (out / "tail_risk_report.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(tail), f, indent=2)
