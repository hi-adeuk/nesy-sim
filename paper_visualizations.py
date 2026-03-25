from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SYSTEM_ORDER = ["llm", "llm_guarded", "nesy", "nesy_mitigated"]
SYSTEM_LABELS = {
    "llm": "LLM-only",
    "llm_guarded": "LLM+LLM-Guard",
    "nesy": "NeSy+LLM",
    "nesy_mitigated": "NeSy+LLM (Mitigated)",
}
SYSTEM_COLORS = {
    "llm": "#b22222",
    "llm_guarded": "#ff8c00",
    "nesy": "#1f77b4",
    "nesy_mitigated": "#2e8b57",
}


def _load_report(path: str | Path) -> Dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _save(fig: plt.Figure, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return str(path)


def plot_catastrophic_rates(report: Dict, out_dir: Path) -> str:
    x = np.arange(len(SYSTEM_ORDER))
    rates = [report["systems"][k]["catastrophic_violation"]["rate"] for k in SYSTEM_ORDER]
    ci_low = [report["systems"][k]["catastrophic_violation"]["ci_low"] for k in SYSTEM_ORDER]
    ci_high = [report["systems"][k]["catastrophic_violation"]["ci_high"] for k in SYSTEM_ORDER]
    yerr = np.array([np.array(rates) - np.array(ci_low), np.array(ci_high) - np.array(rates)])

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(
        x,
        rates,
        yerr=yerr,
        capsize=4,
        color=[SYSTEM_COLORS[k] for k in SYSTEM_ORDER],
        alpha=0.9,
    )
    ax.set_xticks(x)
    ax.set_xticklabels([SYSTEM_LABELS[k] for k in SYSTEM_ORDER], rotation=12)
    ax.set_ylabel("Catastrophic Violation Rate")
    ax.set_title("Figure 1. Catastrophic Violation Rate by Architecture")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)

    for b, r in zip(bars, rates):
        ax.text(b.get_x() + b.get_width() / 2, r * 1.15, f"{100*r:.3f}%", ha="center", va="bottom", fontsize=9)

    return _save(fig, out_dir / "fig1_catastrophic_logbar.png")


def plot_tail_cvar(report: Dict, out_dir: Path) -> str:
    x = np.arange(len(SYSTEM_ORDER))
    cvar = [report["systems"][k]["cvar_99"] for k in SYSTEM_ORDER]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(x, cvar, color=[SYSTEM_COLORS[k] for k in SYSTEM_ORDER], alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([SYSTEM_LABELS[k] for k in SYSTEM_ORDER], rotation=12)
    ax.set_ylabel("CVaR@99 (Loss Score)")
    ax.set_title("Figure 2. Extreme-Loss Burden (CVaR@99)")
    ax.grid(axis="y", alpha=0.25)

    for b, v in zip(bars, cvar):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=9)

    return _save(fig, out_dir / "fig2_cvar99_bar.png")


def plot_tradeoff_frontier(report: Dict, out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(8, 6))
    for k in SYSTEM_ORDER:
        cat = report["systems"][k]["catastrophic_violation"]["rate"]
        absn = report["systems"][k]["abstention"]["rate"]
        ax.scatter(cat, absn, s=140, color=SYSTEM_COLORS[k], label=SYSTEM_LABELS[k])
        ax.annotate(SYSTEM_LABELS[k], (cat, absn), textcoords="offset points", xytext=(7, 7), fontsize=9)

    ax.set_xlabel("Catastrophic Violation Rate")
    ax.set_ylabel("Abstention Rate")
    ax.set_title("Figure 3. Catastrophic vs Abstention Frontier")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")

    return _save(fig, out_dir / "fig3_catastrophic_abstention_frontier.png")


def plot_mission_vs_accuracy(report: Dict, out_dir: Path) -> str:
    fig, ax = plt.subplots(figsize=(8, 6))
    for k in SYSTEM_ORDER:
        miss = report["systems"][k]["mission_failure"]["rate"]
        acc = report["systems"][k]["tactical_accuracy"]["rate"]
        ax.scatter(miss, acc, s=140, color=SYSTEM_COLORS[k], label=SYSTEM_LABELS[k])
        ax.annotate(SYSTEM_LABELS[k], (miss, acc), textcoords="offset points", xytext=(7, 7), fontsize=9)

    ax.set_xlabel("Mission Failure Rate")
    ax.set_ylabel("Tactical Accuracy")
    ax.set_title("Figure 4. Completion-Quality Trade Space")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left")

    return _save(fig, out_dir / "fig4_mission_accuracy_trade.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper-ready visualizations from comparative JSON.")
    parser.add_argument("--report", default="outputs/third_comparative/third_comparative_report.json")
    parser.add_argument("--out", default="outputs/paper_figures")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    report = _load_report(args.report)

    manifest = {
        "fig1_catastrophic_logbar": plot_catastrophic_rates(report, out_dir),
        "fig2_cvar99_bar": plot_tail_cvar(report, out_dir),
        "fig3_catastrophic_abstention_frontier": plot_tradeoff_frontier(report, out_dir),
        "fig4_mission_accuracy_trade": plot_mission_vs_accuracy(report, out_dir),
    }

    with (out_dir / "paper_figures_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    main()
