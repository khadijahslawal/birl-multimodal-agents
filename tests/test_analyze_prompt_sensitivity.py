import unittest

import numpy as np

from birl_multimodal_agents.irl.posterior import make_weight_grid
from scripts.analyze_prompt_sensitivity import (
    temperature_scale,
    paired_ratio_difference,
    parse_args,
    point_biserial,
    ratio,
)


class PromptSensitivityAnalysisTests(unittest.TestCase):
    def test_level_counter_ablation_is_opt_in(self) -> None:
        self.assertFalse(
            parse_args([]).include_level_counter_ablation
        )
        self.assertTrue(
            parse_args(
                ["--include-level-counter-ablation"]
            ).include_level_counter_ablation
        )

    def test_point_biserial(self) -> None:
        self.assertAlmostEqual(point_biserial([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 0.9899, places=3)
        self.assertIsNone(point_biserial([0.1, 0.2, 0.3], [1, 1, 1]))

    def test_ratio_guards_zero_utility(self) -> None:
        self.assertIsNone(ratio({"inspection_cost": 1.0, "answer_utility": 0.0}))
        self.assertAlmostEqual(ratio({"inspection_cost": 1.0, "answer_utility": 4.0}), 0.25)

    def test_paired_difference_is_zero_for_identical_conditions(self) -> None:
        candidates = make_weight_grid(
            information_gain_values=(0.0, 1.0),
            inspection_cost_values=(0.5, 1.0),
            answer_utility_values=(1.0, 2.0),
        )
        matrix = np.random.default_rng(0).normal(size=(10, len(candidates)))
        result = paired_ratio_difference(matrix, matrix, candidates, 50, seed=1, mass=0.9)
        self.assertAlmostEqual(result["difference"], 0.0)
        self.assertEqual(result["interval"], [0.0, 0.0])


class TemperatureScaleTests(unittest.TestCase):
    def test_temperature_one_is_identity_and_large_flattens(self) -> None:
        p = (0.9, 0.05, 0.05)
        np.testing.assert_allclose(temperature_scale(p, 1.0), p)
        flat = temperature_scale(p, 1000.0)
        self.assertAlmostEqual(max(flat), 1 / 3, places=2)
        self.assertAlmostEqual(sum(flat), 1.0)


if __name__ == "__main__":
    unittest.main()
