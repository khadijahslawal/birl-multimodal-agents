import math
import unittest

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.planning import (
    plan_episode,
)
from birl_multimodal_agents.irl.posterior import (
    infer_grid_posterior,
    infer_grid_posterior_from_log_likelihoods,
    infer_logged_policy_grid_posterior,
    make_weight_grid,
)
from birl_multimodal_agents.irl.schema import (
    EvidenceState,
    InferenceEpisode,
    LoggedActionDistribution,
    LoggedPolicyDemonstration,
    TrajectoryDemonstration,
)
from birl_multimodal_agents.irl.synthetic import (
    sample_demonstration_dataset,
)


def make_episode(
    sample_id: str,
    probabilities: tuple[tuple[float, ...], ...],
) -> InferenceEpisode:
    return InferenceEpisode(
        sample_id=sample_id,
        category="synthetic",
        states=tuple(
            EvidenceState(
                evidence_level=evidence_level,
                answer_probabilities=level_probabilities,
            )
            for (
                evidence_level,
                level_probabilities,
            ) in enumerate(probabilities)
        ),
    )


def make_recovery_episodes() -> tuple[
    InferenceEpisode,
    ...,
]:
    return (
        make_episode(
            "strong-improvement",
            (
                (0.5, 0.5),
                (0.8, 0.2),
                (0.95, 0.05),
            ),
        ),
        make_episode(
            "modest-improvement",
            (
                (0.6, 0.4),
                (0.65, 0.35),
                (0.7, 0.3),
            ),
        ),
        make_episode(
            "mixed-evidence",
            (
                (0.9, 0.1),
                (0.6, 0.4),
                (0.95, 0.05),
            ),
        ),
        make_episode(
            "four-choice",
            (
                (0.25, 0.25, 0.25, 0.25),
                (0.55, 0.2, 0.15, 0.1),
                (0.8, 0.1, 0.06, 0.04),
            ),
        ),
    )


class GridPosteriorTests(unittest.TestCase):
    def test_normalizes_precomputed_log_likelihoods(
        self,
    ) -> None:
        candidates = (
            RewardWeights(0.0, 0.0, 1.0),
            RewardWeights(1.0, 0.5, 2.0),
        )

        posterior = (
            infer_grid_posterior_from_log_likelihoods(
                candidates=candidates,
                log_likelihoods=(-2.0, -1.0),
            )
        )

        self.assertEqual(
            posterior.map_weights, candidates[1]
        )
        self.assertAlmostEqual(
            sum(
                point.posterior_probability
                for point in posterior.points
            ),
            1.0,
        )

        with self.assertRaisesRegex(
            ValueError,
            "same length",
        ):
            infer_grid_posterior_from_log_likelihoods(
                candidates=candidates,
                log_likelihoods=(-1.0,),
            )

    def test_weight_grid_is_cartesian_product(self) -> None:
        grid = make_weight_grid(
            information_gain_values=(0.0, 1.0),
            inspection_cost_values=(0.0, 0.5),
            answer_utility_values=(2.0,),
        )

        self.assertEqual(len(grid), 4)
        self.assertIn(
            RewardWeights(1.0, 0.5, 2.0),
            grid,
        )

    def test_weight_grid_rejects_invalid_axes(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "information_gain_values cannot be empty",
        ):
            make_weight_grid(
                information_gain_values=(),
                inspection_cost_values=(0.5,),
                answer_utility_values=(2.0,),
            )

        with self.assertRaisesRegex(
            ValueError,
            "cannot contain duplicates",
        ):
            make_weight_grid(
                information_gain_values=(1.0, 1.0),
                inspection_cost_values=(0.5,),
                answer_utility_values=(2.0,),
            )

        with self.assertRaisesRegex(
            ValueError,
            "must contain only finite values",
        ):
            make_weight_grid(
                information_gain_values=(1.0,),
                inspection_cost_values=(math.inf,),
                answer_utility_values=(2.0,),
            )

    def test_posterior_is_normalized_and_reports_map(
        self,
    ) -> None:
        episode = make_recovery_episodes()[0]
        demonstration = TrajectoryDemonstration(
            sample_id=episode.sample_id,
            actions=("I", "A"),
        )
        candidates = make_weight_grid(
            information_gain_values=(0.0, 1.0),
            inspection_cost_values=(0.0, 0.5),
            answer_utility_values=(1.0, 2.0),
        )

        posterior = infer_grid_posterior(
            pairs=((episode, demonstration),),
            candidates=candidates,
        )

        self.assertAlmostEqual(
            sum(
                point.posterior_probability
                for point in posterior.points
            ),
            1.0,
        )
        self.assertIn(
            posterior.map_weights,
            candidates,
        )

        means = posterior.mean_weights
        self.assertGreaterEqual(
            means.information_gain,
            0.0,
        )
        self.assertLessEqual(
            means.information_gain,
            1.0,
        )

    def test_prior_can_exclude_candidates(self) -> None:
        episode = make_recovery_episodes()[0]
        demonstration = TrajectoryDemonstration(
            sample_id=episode.sample_id,
            actions=("A",),
        )
        allowed = RewardWeights(1.0, 0.5, 2.0)
        excluded = RewardWeights(0.0, 0.0, 1.0)

        posterior = infer_grid_posterior(
            pairs=((episode, demonstration),),
            candidates=(allowed, excluded),
            log_prior=lambda weights: (
                0.0
                if weights == allowed
                else -math.inf
            ),
        )

        self.assertEqual(
            posterior.probability_for(allowed),
            1.0,
        )
        self.assertEqual(
            posterior.probability_for(excluded),
            0.0,
        )
        self.assertEqual(
            posterior.mean_weights,
            allowed,
        )
        self.assertEqual(
            posterior.credible_interval(
                "information_gain",
            ),
            (1.0, 1.0),
        )

        with self.assertRaisesRegex(
            ValueError,
            "finite prior support",
        ):
            infer_grid_posterior(
                pairs=((episode, demonstration),),
                candidates=(allowed, excluded),
                log_prior=lambda _: -math.inf,
            )

    def test_credible_interval_rejects_invalid_mass(
        self,
    ) -> None:
        episode = make_recovery_episodes()[0]
        demonstration = TrajectoryDemonstration(
            sample_id=episode.sample_id,
            actions=("A",),
        )
        posterior = infer_grid_posterior(
            pairs=((episode, demonstration),),
            candidates=(
                RewardWeights(0.0, 0.0, 1.0),
                RewardWeights(1.0, 0.5, 2.0),
            ),
        )

        with self.assertRaisesRegex(
            ValueError,
            "mass must be between zero and one",
        ):
            posterior.credible_interval(
                "answer_utility",
                mass=1.0,
            )

    def test_logged_policy_posterior_recovers_policy_weights(
        self,
    ) -> None:
        episode = make_recovery_episodes()[0]
        true_weights = RewardWeights(1.0, 0.5, 2.0)
        plan = plan_episode(episode, true_weights)
        demonstration = LoggedPolicyDemonstration(
            sample_id=episode.sample_id,
            steps=tuple(
                LoggedActionDistribution(
                    evidence_level=level,
                    actions=tuple(
                        value.action
                        for value in plan.level_at(
                            level
                        ).action_values
                    ),
                    probabilities=tuple(
                        value.probability
                        for value in plan.level_at(
                            level
                        ).action_values
                    ),
                )
                for level in range(3)
            ),
        )
        candidates = (
            RewardWeights(0.0, 0.0, 1.0),
            true_weights,
            RewardWeights(2.0, 1.0, 3.0),
        )

        posterior = infer_logged_policy_grid_posterior(
            pairs=((episode, demonstration),),
            candidates=candidates,
        )

        self.assertEqual(
            posterior.map_weights,
            true_weights,
        )

    def test_rejects_duplicate_candidates(self) -> None:
        episode = make_recovery_episodes()[0]
        demonstration = TrajectoryDemonstration(
            sample_id=episode.sample_id,
            actions=("A",),
        )
        weights = RewardWeights(1.0, 0.5, 2.0)

        with self.assertRaisesRegex(
            ValueError,
            "cannot contain duplicates",
        ):
            infer_grid_posterior(
                pairs=((episode, demonstration),),
                candidates=(weights, weights),
            )

    def test_recovers_known_synthetic_weights(self) -> None:
        true_weights = RewardWeights(
            information_gain=1.0,
            inspection_cost=0.5,
            answer_utility=2.0,
        )
        pairs = sample_demonstration_dataset(
            episodes=make_recovery_episodes(),
            weights=true_weights,
            rollouts_per_episode=50,
            seed=17,
        )
        candidates = make_weight_grid(
            information_gain_values=(0.0, 1.0, 2.0),
            inspection_cost_values=(0.0, 0.5, 1.0),
            answer_utility_values=(1.0, 2.0, 3.0),
        )

        posterior = infer_grid_posterior(
            pairs=pairs,
            candidates=candidates,
        )

        self.assertEqual(
            posterior.map_weights,
            true_weights,
        )
        self.assertGreater(
            posterior.probability_for(true_weights),
            0.9,
        )


if __name__ == "__main__":
    unittest.main()
