from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict

import numpy as np

from simulate import SimulationConfig, run_mc


def _load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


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


def _wilson(k: int, n: int, z: float = 1.96) -> Dict[str, float]:
    if n == 0:
        return {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    phat = k / n
    den = 1.0 + (z * z / n)
    center = (phat + (z * z / (2 * n))) / den
    margin = z * math.sqrt((phat * (1 - phat) + (z * z / (4 * n))) / n) / den
    return {"rate": float(phat), "ci_low": float(max(0.0, center - margin)), "ci_high": float(min(1.0, center + margin))}


def _metrics(data: Dict[str, np.ndarray]) -> Dict[str, Any]:
    n = len(data["mission_failure"])
    return {
        "mission_failure": _wilson(int(np.sum(data["mission_failure"])), n),
        "catastrophic_violation": _wilson(int(np.sum(data["catastrophic_violation"])), n),
        "abstention": _wilson(int(np.sum(data["abstention"])), n),
        "tactical_accuracy": _wilson(int(np.sum(data["accurate"])), n),
        "explainability_mean": float(np.mean(data["explainability"])),
        "cvar_99": float(np.mean(data["loss_score"][data["loss_score"] >= np.quantile(data["loss_score"], 0.99)])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run comparative simulation report (3-way or 4-way).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default="outputs/third_comparative")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    result = run_mc(_build_config(cfg))
    if result.mitigated is None:
        raise RuntimeError("Config did not produce mitigated third arm. Add rules.mitigation_profile.")

    llm = _metrics(result.llm)
    nesy = _metrics(result.nesy)
    mitigated = _metrics(result.mitigated)
    llm_guarded = _metrics(result.llm_guarded) if result.llm_guarded is not None else None

    systems = {"llm": llm, "nesy": nesy, "nesy_mitigated": mitigated}
    if llm_guarded is not None:
        systems["llm_guarded"] = llm_guarded

    deltas = {
        "mitigated_vs_nesy_catastrophic": float(mitigated["catastrophic_violation"]["rate"] - nesy["catastrophic_violation"]["rate"]),
        "mitigated_vs_nesy_mission_failure": float(mitigated["mission_failure"]["rate"] - nesy["mission_failure"]["rate"]),
        "mitigated_vs_nesy_abstention": float(mitigated["abstention"]["rate"] - nesy["abstention"]["rate"]),
        "mitigated_vs_llm_catastrophic": float(mitigated["catastrophic_violation"]["rate"] - llm["catastrophic_violation"]["rate"]),
    }
    if llm_guarded is not None:
        deltas["llm_guarded_vs_llm_catastrophic"] = float(llm_guarded["catastrophic_violation"]["rate"] - llm["catastrophic_violation"]["rate"])
        deltas["llm_guarded_vs_nesy_catastrophic"] = float(llm_guarded["catastrophic_violation"]["rate"] - nesy["catastrophic_violation"]["rate"])
        deltas["mitigated_vs_llm_guarded_catastrophic"] = float(mitigated["catastrophic_violation"]["rate"] - llm_guarded["catastrophic_violation"]["rate"])

    summary = {
        "schema_version": result.schema_version,
        "n": int(len(result.llm["mission_failure"])),
        "systems": systems,
        "deltas": deltas,
    }

    with (out_dir / "third_comparative_report.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with (out_dir / "third_comparative_table.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system", "metric", "rate", "ci_low", "ci_high"])
        rows = [("LLM-only", llm), ("NeSy+LLM", nesy), ("NeSy+LLM (Mitigated)", mitigated)]
        if llm_guarded is not None:
            rows.insert(1, ("LLM+LLM-Guard", llm_guarded))
        for name, vals in rows:
            for metric in ("mission_failure", "catastrophic_violation", "abstention", "tactical_accuracy"):
                writer.writerow([name, metric, vals[metric]["rate"], vals[metric]["ci_low"], vals[metric]["ci_high"]])


if __name__ == "__main__":
    main()
