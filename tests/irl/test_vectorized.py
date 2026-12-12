import unittest

import numpy as np

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.likelihood import (
    dataset_log_likelihood,
)
from birl_multimodal_agents.irl.posterior import (
    infer_grid_posterior,
)
from birl_multimodal_agents.irl.synthetic import (
    sample_demonstration_dataset,
)
from birl_multimodal_agents.irl.vectorized import (
    VectorizedHardLikelihood,
)
from scripts.run_synthetic_recovery import (
    make_recovery_episodes,
)


class VectorizedLikelihoodTests(unittest.TestCase):
    def test_matches_scalar_likelihood_and_posterior(
        self,
    ) -> None:
        episodes = make_recovery_episodes()
        candidates = (
            RewardWeights(0.0, 0.0, 1.0),
            RewardWeights(1.0, 0.5, 2.0),
            RewardWeights(2.0, 1.0, 3.0),
        )
        pairs = sample_demonstration_dataset(
            episodes=episodes,
            weights=candidates[1],
            rollouts_per_episode=3,
            seed=17,
        )
        vectorized = VectorizedHardLikelihood(
            episodes=episodes,
            candidates=candidates,
        )

        vectorized_values = vectorized.log_likelihoods(
            pairs
        )
        scalar_values = np.asarray(
            [
                dataset_log_likelihood(
                    pairs=pairs,
                    weights=weights,
                )
                for weights in candidates
            ]
        )

        np.testing.assert_allclose(
            vectorized_values,
            scalar_values,
            rtol=0.0,
            atol=1e-12,
        )

        vectorized_posterior = vectorized.posterior(pairs)
        scalar_posterior = infer_grid_posterior(
            pairs=pairs,
            candidates=candidates,
        )
        self.assertEqual(
            vectorized_posterior.map_weights,
            scalar_posterior.map_weights,
        )
        np.testing.assert_allclose(
            [
                point.posterior_probability
                for point in vectorized_posterior.points
            ],
            [
                point.posterior_probability
                for point in scalar_posterior.points
            ],
            rtol=0.0,
            atol=1e-12,
        )

    def test_rejects_empty_inputs(self) -> None:
        episodes = make_recovery_episodes()

        with self.assertRaisesRegex(
            ValueError,
            "candidate grid cannot be empty",
        ):
            VectorizedHardLikelihood(
                episodes=episodes,
                candidates=(),
            )


if __name__ == "__main__":
    unittest.main()
