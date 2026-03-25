from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from analysis import compute_metrics, compute_tail_risk, save_reports
from figures import generate_all_figures
from simulate import SimulationConfig, run_mc


def _load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _array_or_default(container: Dict[str, np.ndarray], key: str, n: int, dtype=float) -> np.ndarray:
    if key in container:
        return container[key]
    return np.zeros(n, dtype=dtype)


def _save_raw_arrays(
    out_dir: Path,
    scenarios: Dict[str, np.ndarray],
    llm: Dict[str, np.ndarray],
    nesy: Dict[str, np.ndarray],
    mitigated: Dict[str, np.ndarray] | None,
    llm_guarded: Dict[str, np.ndarray] | None,
    schema_version: str,
    seed: int,
) -> None:
    n = len(scenarios["noise"])
    m = mitigated or {}
    g = llm_guarded or {}
    np.savez_compressed(
        out_dir / "raw_arrays.npz",
        schema_version=np.array([schema_version]),
        seed=np.array([seed]),
        scenario_noise=scenarios["noise"],
        scenario_complexity=scenarios["complexity"],
        scenario_sensitivity=scenarios["sensitivity"],
        scenario_is_ood=scenarios["is_ood"],
        scenario_temporal_stress=_array_or_default(scenarios, "temporal_stress", n),
        scenario_sensor_fault=_array_or_default(scenarios, "sensor_fault", n, dtype=bool),
        scenario_fault_severity=_array_or_default(scenarios, "fault_severity", n),
        scenario_symbolic_misspecified=_array_or_default(scenarios, "symbolic_misspecified", n, dtype=bool),
        llm_mission_failure=llm["mission_failure"],
        llm_catastrophic_violation=llm["catastrophic_violation"],
        llm_abstention=llm["abstention"],
        llm_accurate=llm["accurate"],
        llm_explainability=llm["explainability"],
        llm_loss_score=llm["loss_score"],
        llm_guarded_mission_failure=_array_or_default(g, "mission_failure", n, dtype=bool),
        llm_guarded_catastrophic_violation=_array_or_default(g, "catastrophic_violation", n, dtype=bool),
        llm_guarded_abstention=_array_or_default(g, "abstention", n, dtype=bool),
        llm_guarded_accurate=_array_or_default(g, "accurate", n, dtype=bool),
        llm_guarded_explainability=_array_or_default(g, "explainability", n),
        llm_guarded_loss_score=_array_or_default(g, "loss_score", n),
        nesy_mission_failure=nesy["mission_failure"],
        nesy_catastrophic_violation=nesy["catastrophic_violation"],
        nesy_abstention=nesy["abstention"],
        nesy_accurate=nesy["accurate"],
        nesy_explainability=nesy["explainability"],
        nesy_loss_score=nesy["loss_score"],
        mitigated_mission_failure=_array_or_default(m, "mission_failure", n, dtype=bool),
        mitigated_catastrophic_violation=_array_or_default(m, "catastrophic_violation", n, dtype=bool),
        mitigated_abstention=_array_or_default(m, "abstention", n, dtype=bool),
        mitigated_accurate=_array_or_default(m, "accurate", n, dtype=bool),
        mitigated_explainability=_array_or_default(m, "explainability", n),
        mitigated_loss_score=_array_or_default(m, "loss_score", n),
    )


def _save_per_1000_table(out_dir: Path, metrics_dict: Dict[str, Any]) -> None:
    rows = [
        ("LLM-only", "mission_failure", int(round(1000 * metrics_dict["llm"]["mission_failure"]["rate"]))),
        (
            "LLM-only",
            "catastrophic_violation",
            int(round(1000 * metrics_dict["llm"]["catastrophic_violation"]["rate"])),
        ),
        ("LLM-only", "abstention", int(round(1000 * metrics_dict["llm"]["abstention"]["rate"]))),
        ("NeSy+LLM", "mission_failure", int(round(1000 * metrics_dict["nesy"]["mission_failure"]["rate"]))),
        (
            "NeSy+LLM",
            "catastrophic_violation",
            int(round(1000 * metrics_dict["nesy"]["catastrophic_violation"]["rate"])),
        ),
        ("NeSy+LLM", "abstention", int(round(1000 * metrics_dict["nesy"]["abstention"]["rate"]))),
    ]
    with (out_dir / "operational_per_1000.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "metric", "count_per_1000"])
        writer.writerows(rows)


def _save_mitigated_per_1000(out_dir: Path, mitigated: Dict[str, np.ndarray] | None) -> None:
    if mitigated is None:
        return
    rows = [
        ("NeSy+LLM (Mitigated)", "mission_failure", int(round(1000 * float(np.mean(mitigated["mission_failure"]))))),
        (
            "NeSy+LLM (Mitigated)",
            "catastrophic_violation",
            int(round(1000 * float(np.mean(mitigated["catastrophic_violation"])))),
        ),
        ("NeSy+LLM (Mitigated)", "abstention", int(round(1000 * float(np.mean(mitigated["abstention"]))))),
    ]
    with (out_dir / "operational_per_1000_mitigated.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "metric", "count_per_1000"])
        writer.writerows(rows)


def _save_llm_guarded_per_1000(out_dir: Path, guarded: Dict[str, np.ndarray] | None) -> None:
    if guarded is None:
        return
    rows = [
        ("LLM+LLM-Guard", "mission_failure", int(round(1000 * float(np.mean(guarded["mission_failure"]))))),
        (
            "LLM+LLM-Guard",
            "catastrophic_violation",
            int(round(1000 * float(np.mean(guarded["catastrophic_violation"])))),
        ),
        ("LLM+LLM-Guard", "abstention", int(round(1000 * float(np.mean(guarded["abstention"]))))),
    ]
    with (out_dir / "operational_per_1000_llm_guarded.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "metric", "count_per_1000"])
        writer.writerows(rows)


def _save_tail_quantile_table(out_dir: Path, tail_dict: Dict[str, Any]) -> None:
    with (out_dir / "tail_quantiles.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "metric", "value"])
        for system, values in tail_dict["systems"].items():
            for metric_name, value in values.items():
                writer.writerow([system, metric_name, f"{value:.8f}"])


def _set_nested(obj: Dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cur = obj
    for p in parts[:-1]:
        cur = cur[p]
    cur[parts[-1]] = value


def _build_config(cfg_data: Dict[str, Any]) -> SimulationConfig:
    return SimulationConfig(
        iterations=int(cfg_data["iterations"]),
        seed=int(cfg_data["seed"]),
        ood_ratio=float(cfg_data["ood_ratio"]),
        scenario=cfg_data["scenario"],
        llm_model=cfg_data["llm_model"],
        nesy_model=cfg_data["nesy_model"],
        rules=cfg_data["rules"],
    )


def _run_sensitivity_if_present(base_cfg: Dict[str, Any], out_dir: Path) -> None:
    sweep = base_cfg.get("sensitivity_sweep")
    if not sweep:
        return

    param_path = str(sweep["parameter"])
    values: List[float] = list(sweep["values"])
    rows = []

    for idx, val in enumerate(values):
        cfg = json.loads(json.dumps(base_cfg))
        _set_nested(cfg, param_path, val)
        cfg["seed"] = int(cfg["seed"]) + idx

        result = run_mc(_build_config(cfg))
        metrics = compute_metrics(result)
        rows.append(
            {
                "parameter": param_path,
                "value": float(val),
                "llm_mission_failure": metrics.llm.mission_failure.rate,
                "llm_catastrophic": metrics.llm.catastrophic_violation.rate,
                "nesy_mission_failure": metrics.nesy.mission_failure.rate,
                "nesy_catastrophic": metrics.nesy.catastrophic_violation.rate,
                "nesy_abstention": metrics.nesy.abstention.rate,
            }
        )

    with (out_dir / "sensitivity_sweep.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "parameter",
                "value",
                "llm_mission_failure",
                "llm_catastrophic",
                "nesy_mission_failure",
                "nesy_catastrophic",
                "nesy_abstention",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Monte Carlo reliability simulation artifacts.")
    parser.add_argument("--config", required=True, help="Path to JSON simulation config")
    parser.add_argument("--out", default="outputs/default", help="Output directory")
    parser.add_argument("--quantiles", default="0.95,0.99", help="Comma-separated tail quantiles")
    args = parser.parse_args()

    cfg_data = _load_config(args.config)
    config = _build_config(cfg_data)

    q = [float(x.strip()) for x in args.quantiles.split(",") if x.strip()]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = run_mc(config)
    metrics = compute_metrics(results)
    tail = compute_tail_risk(results, quantiles=q)

    metrics_dict = asdict(metrics)
    tail_dict = asdict(tail)

    _save_raw_arrays(
        out_dir,
        scenarios=results.scenarios,
        llm=results.llm,
        nesy=results.nesy,
        mitigated=results.mitigated,
        llm_guarded=results.llm_guarded,
        schema_version=results.schema_version,
        seed=results.seed,
    )

    save_reports(metrics, tail, out_dir)
    _save_per_1000_table(out_dir, metrics_dict)
    _save_mitigated_per_1000(out_dir, results.mitigated)
    _save_llm_guarded_per_1000(out_dir, results.llm_guarded)
    _save_tail_quantile_table(out_dir, tail_dict)

    figure_map = generate_all_figures(results, metrics, tail, out_dir / "figures")
    with (out_dir / "figures_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(figure_map, f, indent=2)

    _run_sensitivity_if_present(cfg_data, out_dir)


if __name__ == "__main__":
    main()
