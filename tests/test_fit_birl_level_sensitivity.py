import unittest

import numpy as np

from birl_multimodal_agents.irl.posterior import make_weight_grid
from birl_multimodal_agents.irl.vectorized import VectorizedHardLikelihood
from scripts.fit_birl_level_sensitivity import (
    axis,
    bootstrap_question_resamples,
    level_filtered_log_likelihoods,
    per_episode_log_likelihoods,
    predicted_level0_inspection,
)
from tests.irl.test_evaluation import make_record


class LevelSensitivityTests(unittest.TestCase):
    def setUp(self) -> None:
        records = [make_record(f"q{i}", "direct_attributes", "A" if i % 3 else "B") for i in range(6)]
        self.pairs = tuple((r.forced_evidence.episode, r.demonstration) for r in records)
        self.candidates = make_weight_grid(
            information_gain_values=(0.0, 1.0),
            inspection_cost_values=(0.0, 0.5),
            answer_utility_values=(1.0, 2.0),
        )
        self.model = VectorizedHardLikelihood(
            episodes=(episode for episode, _ in self.pairs),
            candidates=self.candidates,
        )

    def test_all_levels_match_vectorized_likelihood(self) -> None:
        values, decisions = level_filtered_log_likelihoods(self.model, self.pairs, (0, 1, 2))
        np.testing.assert_allclose(values, self.model.log_likelihoods(self.pairs))
        self.assertEqual(decisions, 12)

    def test_level_subsets_add_up(self) -> None:
        level0, n0 = level_filtered_log_likelihoods(self.model, self.pairs, (0,))
        later, n1 = level_filtered_log_likelihoods(self.model, self.pairs, (1, 2))
        everything, _ = level_filtered_log_likelihoods(self.model, self.pairs, (0, 1, 2))
        np.testing.assert_allclose(level0 + later, everything)
        self.assertEqual((n0, n1), (6, 6))

    def test_per_episode_matrix_sums_to_dataset(self) -> None:
        matrix = per_episode_log_likelihoods(self.model, self.pairs, (1, 2))
        self.assertEqual(matrix.shape, (6, len(self.candidates)))
        np.testing.assert_allclose(
            matrix.sum(axis=0),
            level_filtered_log_likelihoods(self.model, self.pairs, (1, 2))[0],
        )

    def test_bootstrap_is_deterministic(self) -> None:
        matrix = per_episode_log_likelihoods(self.model, self.pairs, (0, 1, 2))
        first = bootstrap_question_resamples(matrix, self.candidates, 20, seed=1, mass=0.9)
        second = bootstrap_question_resamples(matrix, self.candidates, 20, seed=1, mass=0.9)
        self.assertEqual(first, second)

    def test_predicted_inspection_is_a_probability(self) -> None:
        value = predicted_level0_inspection(self.model, 0)
        self.assertGreaterEqual(value, 0.0)
        self.assertLessEqual(value, 1.0)

    def test_axis_is_inclusive(self) -> None:
        self.assertEqual(axis(-0.5, 0.5, 0.25), (-0.5, -0.25, 0.0, 0.25, 0.5))


if __name__ == "__main__":
    unittest.main()
