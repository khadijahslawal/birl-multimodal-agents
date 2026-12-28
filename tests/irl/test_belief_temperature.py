import unittest

import numpy as np

from birl_multimodal_agents.irl.belief_temperature import (
    iterate_temperature_policies,
    joint_posterior,
    marginal_interval,
    temper,
    tempered_episode,
)
from birl_multimodal_agents.irl.features import RewardWeights
from birl_multimodal_agents.irl.posterior import make_weight_grid
from birl_multimodal_agents.irl.schema import EvidenceState, InferenceEpisode
from birl_multimodal_agents.irl.vectorized import VectorizedHardLikelihood


def episode(sample_id="q0"):
    return InferenceEpisode(
        sample_id=sample_id,
        category="direct_attributes",
        states=(
            EvidenceState(0, (0.9, 0.1)),
            EvidenceState(1, (0.7, 0.3)),
            EvidenceState(2, (0.95, 0.05)),
        ),
    )


class TemperTests(unittest.TestCase):
    def test_temperature_one_is_identity(self) -> None:
        np.testing.assert_allclose(temper((0.9, 0.1), 1.0), (0.9, 0.1))

    def test_high_temperature_flattens_and_low_sharpens(self) -> None:
        self.assertLess(max(temper((0.9, 0.1), 10.0)), 0.6)
        self.assertGreater(max(temper((0.9, 0.1), 0.5)), 0.98)
        with self.assertRaises(ValueError):
            temper((0.5, 0.5), 0.0)

    def test_tempered_episode_changes_only_requested_levels(self) -> None:
        e = tempered_episode(episode(), 10.0, 1.0)
        self.assertNotAlmostEqual(e.state_at(0).answer_probabilities[0], 0.9)
        np.testing.assert_allclose(e.state_at(1).answer_probabilities, (0.7, 0.3))
        np.testing.assert_allclose(e.state_at(2).answer_probabilities, (0.95, 0.05))


class PolicyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = make_weight_grid(
            information_gain_values=(0.0, 2.0),
            inspection_cost_values=(0.0, 1.0),
            answer_utility_values=(1.0, 3.0),
        )
        self.episodes = (episode("q0"), episode("q1"))

    def test_unit_temperatures_match_original_likelihood(self) -> None:
        demos = {"q0": ("I", "A"), "q1": ("A",)}
        (_, _, policies), = list(
            iterate_temperature_policies(self.episodes, self.candidates, (1.0,), (1.0,))
        )
        matrix = policies.per_episode_log_likelihoods(demos, ("q0", "q1"))
        original = VectorizedHardLikelihood(self.episodes, self.candidates)
        from birl_multimodal_agents.irl.schema import TrajectoryDemonstration

        pairs = tuple(
            (e, TrajectoryDemonstration(sample_id=e.sample_id, actions=demos[e.sample_id]))
            for e in self.episodes
        )
        np.testing.assert_allclose(matrix.sum(axis=0), original.log_likelihoods(pairs))

    def test_level_filter_and_inspection_rate(self) -> None:
        demos = {"q0": ("I", "A"), "q1": ("A",)}
        (_, _, policies), = list(
            iterate_temperature_policies(self.episodes, self.candidates, (2.0,), (1.0,))
        )
        later = policies.per_episode_log_likelihoods(demos, ("q0", "q1"), levels=(1, 2))
        self.assertTrue(np.all(later[1] == 0.0))  # q1 has no Level 1-2 decisions
        rate = policies.mean_level0_inspection()
        self.assertTrue(np.all((rate >= 0) & (rate <= 1)))

    def test_flatter_level0_belief_raises_inspection(self) -> None:
        rates = {}
        for _, _, policies in iterate_temperature_policies(
            self.episodes, self.candidates, (1.0, 10.0), (1.0,)
        ):
            rates[policies.level0_temperature] = policies.mean_level0_inspection()
        weights = RewardWeights(information_gain=2.0, inspection_cost=0.0, answer_utility=3.0)
        index = self.candidates.index(weights)
        self.assertGreater(rates[10.0][index], rates[1.0][index])


class PosteriorHelperTests(unittest.TestCase):
    def test_joint_posterior_normalises(self) -> None:
        post = joint_posterior(np.array([[0.0, -1.0], [-2.0, -50.0]]))
        self.assertAlmostEqual(post.sum(), 1.0)
        self.assertEqual(np.argmax(post), 0)

    def test_marginal_interval(self) -> None:
        self.assertEqual(marginal_interval([1, 2, 3], np.array([0.0, 1.0, 0.0])), (2.0, 2.0))
        self.assertEqual(marginal_interval([1, 2, 3], np.array([0.5, 0.0, 0.5])), (1.0, 3.0))


if __name__ == "__main__":
    unittest.main()
