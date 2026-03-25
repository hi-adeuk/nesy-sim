from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from analysis import MetricsReport, TailRiskReport
from simulate import SimulationResult


def _prepare_dir(path: str | Path) -> Path:
    out = Path(path)
    out.mkdir(parents=True, exist_ok=True)
    return out


def plot_failure_distribution_overlay(results: SimulationResult, output_dir: str | Path) -> Path:
    out = _prepare_dir(output_dir)
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 1, 50)
    ax.hist(results.llm["loss_score"], bins=bins, density=True, alpha=0.45, label="LLM-only", color="#b22222")
    ax.hist(results.nesy["loss_score"], bins=bins, density=True, alpha=0.45, label="NeSy+LLM", color="#1f77b4")
    ax.set_title("Failure Distribution: Fat Tail vs Truncated")
    ax.set_xlabel("Mission Loss Score")
    ax.set_ylabel("Density")
    ax.legend()
    path = out / "failure_distribution_overlay.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_reliability_vs_complexity(metrics: MetricsReport, output_dir: str | Path) -> Path:
    out = _prepare_dir(output_dir)
    keys = list(metrics.reliability_floor_by_complexity.keys())
    x = np.arange(len(keys))
    y_llm = [metrics.reliability_floor_by_complexity[k]["llm"] for k in keys]
    y_nesy = [metrics.reliability_floor_by_complexity[k]["nesy"] for k in keys]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, y_llm, marker="o", label="LLM-only", color="#b22222")
    ax.plot(x, y_nesy, marker="o", label="NeSy+LLM", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=15)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Reliability Floor (1 - mission failure)")
    ax.set_xlabel("Constraint Complexity Bands")
    ax.set_title("Reliability Floor vs Constraint Complexity")
    ax.legend()
    path = out / "reliability_vs_complexity.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_catastrophic_abstention_frontier(metrics: MetricsReport, output_dir: str | Path) -> Path:
    out = _prepare_dir(output_dir)

    fig, ax = plt.subplots(figsize=(7, 5))
    points = {
        "LLM-only": (metrics.llm.catastrophic_violation.rate, metrics.llm.abstention.rate, "#b22222"),
        "NeSy+LLM": (metrics.nesy.catastrophic_violation.rate, metrics.nesy.abstention.rate, "#1f77b4"),
    }

    for label, (xv, yv, color) in points.items():
        ax.scatter([xv], [yv], s=120, label=label, color=color)
        ax.annotate(label, (xv, yv), textcoords="offset points", xytext=(6, 6))

    ax.set_xlabel("Catastrophic Violation Rate")
    ax.set_ylabel("Abstention Rate")
    ax.set_title("Catastrophic vs Abstention Tradeoff")
    ax.grid(alpha=0.25)
    ax.legend()
    path = out / "catastrophic_vs_abstention_frontier.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_ccdf_tail(tail_risk: TailRiskReport, output_dir: str | Path) -> Path:
    out = _prepare_dir(output_dir)

    fig, ax = plt.subplots(figsize=(8, 5))
    for label, color in (("llm", "#b22222"), ("nesy", "#1f77b4")):
        x = np.asarray(tail_risk.ccdf[label]["x"])
        y = np.asarray(tail_risk.ccdf[label]["y"])
        ax.semilogy(x, np.clip(y, 1e-6, 1.0), label=label.upper(), color=color)

    ax.set_xlabel("Loss Threshold")
    ax.set_ylabel("P(Loss >= threshold)")
    ax.set_title("Tail Exceedance (CCDF)")
    ax.grid(alpha=0.25)
    ax.legend()
    path = out / "ccdf_tail_exceedance.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def generate_all_figures(
    results: SimulationResult,
    metrics: MetricsReport,
    tail_risk: TailRiskReport,
    output_dir: str | Path,
) -> Dict[str, str]:
    return {
        "failure_distribution_overlay": str(plot_failure_distribution_overlay(results, output_dir)),
        "reliability_vs_complexity": str(plot_reliability_vs_complexity(metrics, output_dir)),
        "catastrophic_vs_abstention_frontier": str(plot_catastrophic_abstention_frontier(metrics, output_dir)),
        "ccdf_tail_exceedance": str(plot_ccdf_tail(tail_risk, output_dir)),
    }
