from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np

from analysis import compute_metrics, compute_tail_risk, save_reports
from figures import generate_all_figures
from simulate import SimulationConfig, run_mc


class MonteCarloFrameworkTests(unittest.TestCase):
    @staticmethod
    def _load_cfg(path: str) -> dict:
        with Path(path).open("r", encoding="utf-8") as f:
            return json.load(f)

    def test_seed_reproducibility(self) -> None:
        cfg = self._load_cfg("configs/edge_heavy.json")
        cfg["iterations"] = 5000

        result_a = run_mc(
            SimulationConfig(
                iterations=cfg["iterations"],
                seed=cfg["seed"],
                ood_ratio=cfg["ood_ratio"],
                scenario=cfg["scenario"],
                llm_model=cfg["llm_model"],
                nesy_model=cfg["nesy_model"],
                rules=cfg["rules"],
            )
        )
        result_b = run_mc(
            SimulationConfig(
                iterations=cfg["iterations"],
                seed=cfg["seed"],
                ood_ratio=cfg["ood_ratio"],
                scenario=cfg["scenario"],
                llm_model=cfg["llm_model"],
                nesy_model=cfg["nesy_model"],
                rules=cfg["rules"],
            )
        )

        for key in result_a.scenarios:
            self.assertTrue(np.array_equal(result_a.scenarios[key], result_b.scenarios[key]))
        for key in result_a.llm:
            self.assertTrue(np.array_equal(result_a.llm[key], result_b.llm[key]))
            self.assertTrue(np.array_equal(result_a.nesy[key], result_b.nesy[key]))

    def test_behavioral_validity_constraints(self) -> None:
        cfg = self._load_cfg("configs/edge_heavy.json")
        cfg["iterations"] = 20000
        result = run_mc(
            SimulationConfig(
                iterations=cfg["iterations"],
                seed=cfg["seed"],
                ood_ratio=cfg["ood_ratio"],
                scenario=cfg["scenario"],
                llm_model=cfg["llm_model"],
                nesy_model=cfg["nesy_model"],
                rules=cfg["rules"],
            )
        )

        llm_cat = float(np.mean(result.llm["catastrophic_violation"]))
        nesy_cat = float(np.mean(result.nesy["catastrophic_violation"]))
        llm_abs = float(np.mean(result.llm["abstention"]))
        nesy_abs = float(np.mean(result.nesy["abstention"]))

        self.assertGreater(llm_cat, 0.0)
        self.assertEqual(nesy_cat, 0.0)
        self.assertGreater(nesy_abs, llm_abs)

    def test_convergence_key_metric(self) -> None:
        cfg = self._load_cfg("configs/edge_heavy.json")

        small = run_mc(
            SimulationConfig(
                iterations=20000,
                seed=cfg["seed"],
                ood_ratio=cfg["ood_ratio"],
                scenario=cfg["scenario"],
                llm_model=cfg["llm_model"],
                nesy_model=cfg["nesy_model"],
                rules=cfg["rules"],
            )
        )
        large = run_mc(
            SimulationConfig(
                iterations=80000,
                seed=cfg["seed"],
                ood_ratio=cfg["ood_ratio"],
                scenario=cfg["scenario"],
                llm_model=cfg["llm_model"],
                nesy_model=cfg["nesy_model"],
                rules=cfg["rules"],
            )
        )

        small_rate = float(np.mean(small.llm["mission_failure"]))
        large_rate = float(np.mean(large.llm["mission_failure"]))
        self.assertLess(abs(small_rate - large_rate), 0.03)

    def test_output_integrity_reports_and_figures(self) -> None:
        cfg = self._load_cfg("configs/baseline.json")
        cfg["iterations"] = 5000
        result = run_mc(
            SimulationConfig(
                iterations=cfg["iterations"],
                seed=cfg["seed"],
                ood_ratio=cfg["ood_ratio"],
                scenario=cfg["scenario"],
                llm_model=cfg["llm_model"],
                nesy_model=cfg["nesy_model"],
                rules=cfg["rules"],
            )
        )
        metrics = compute_metrics(result)
        tail = compute_tail_risk(result, quantiles=[0.95, 0.99])

        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir)
            save_reports(metrics, tail, out)
            fig_map = generate_all_figures(result, metrics, tail, out / "figures")

            self.assertTrue((out / "metrics_report.json").exists())
            self.assertTrue((out / "tail_risk_report.json").exists())
            self.assertIn("failure_distribution_overlay", fig_map)
            for _, p in fig_map.items():
                self.assertTrue(Path(p).exists())

            metrics_obj = json.loads((out / "metrics_report.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics_obj["schema_version"], result.schema_version)
            self.assertEqual(metrics_obj["n"], cfg["iterations"])
            self.assertEqual(asdict(metrics)["schema_version"], result.schema_version)

    def test_realism_plus_modes_present(self) -> None:
        cfg = self._load_cfg("configs/realism_plus.json")
        cfg["iterations"] = 20000
        result = run_mc(
            SimulationConfig(
                iterations=cfg["iterations"],
                seed=cfg["seed"],
                ood_ratio=cfg["ood_ratio"],
                scenario=cfg["scenario"],
                llm_model=cfg["llm_model"],
                nesy_model=cfg["nesy_model"],
                rules=cfg["rules"],
            )
        )

        self.assertGreater(float(np.mean(result.scenarios["sensor_fault"])), 0.0)
        self.assertGreater(float(np.mean(result.scenarios["temporal_stress"])), 0.0)
        self.assertGreater(float(np.mean(result.nesy["catastrophic_violation"])), 0.0)

    def test_llm_guarded_competitor_present(self) -> None:
        cfg = self._load_cfg("configs/third_comparative_mitigated.json")
        cfg["iterations"] = 20000
        result = run_mc(
            SimulationConfig(
                iterations=cfg["iterations"],
                seed=cfg["seed"],
                ood_ratio=cfg["ood_ratio"],
                scenario=cfg["scenario"],
                llm_model=cfg["llm_model"],
                nesy_model=cfg["nesy_model"],
                rules=cfg["rules"],
            )
        )

        self.assertIsNotNone(result.llm_guarded)
        self.assertGreater(float(np.mean(result.llm_guarded["abstention"])), 0.0)
        self.assertLess(
            float(np.mean(result.llm_guarded["catastrophic_violation"])),
            float(np.mean(result.llm["catastrophic_violation"])),
        )


if __name__ == "__main__":
    unittest.main()
