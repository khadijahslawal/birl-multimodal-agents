import math
import unittest

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.likelihood import (
    dataset_log_likelihood,
    demonstration_log_likelihood,
    logged_policy_dataset_log_likelihood,
    logged_policy_log_likelihood,
    mean_action_log_likelihood,
    mean_logged_policy_log_likelihood,
)
from birl_multimodal_agents.irl.planning import (
    plan_episode,
)
from birl_multimodal_agents.irl.schema import (
    EvidenceState,
    InferenceEpisode,
    LoggedActionDistribution,
    LoggedPolicyDemonstration,
    TrajectoryDemonstration,
)


def make_episode(
    sample_id: str = "example-1",
) -> InferenceEpisode:
    return InferenceEpisode(
        sample_id=sample_id,
        category="direct_attributes",
        states=(
            EvidenceState(
                evidence_level=0,
                answer_probabilities=(0.5, 0.5),
            ),
            EvidenceState(
                evidence_level=1,
                answer_probabilities=(0.8, 0.2),
            ),
            EvidenceState(
                evidence_level=2,
                answer_probabilities=(0.9, 0.1),
            ),
        ),
    )


class LikelihoodTests(unittest.TestCase):
    def test_immediate_answer_matches_planned_probability(
        self,
    ) -> None:
        episode = make_episode()
        demonstration = TrajectoryDemonstration(
            sample_id=episode.sample_id,
            actions=("A",),
        )
        weights = RewardWeights(
            information_gain=0.0,
            inspection_cost=0.5,
            answer_utility=2.0,
        )

        plan = plan_episode(
            episode=episode,
            weights=weights,
        )
        expected = math.log(
            plan.level_at(0).probability_for("A")
        )

        actual = demonstration_log_likelihood(
            episode=episode,
            demonstration=demonstration,
            weights=weights,
        )

        self.assertAlmostEqual(actual, expected)

    def test_multistep_likelihood_sums_action_terms(
        self,
    ) -> None:
        episode = make_episode()
        demonstration = TrajectoryDemonstration(
            sample_id=episode.sample_id,
            actions=("I", "I", "A"),
        )
        weights = RewardWeights(
            information_gain=1.0,
            inspection_cost=0.25,
            answer_utility=2.0,
        )

        plan = plan_episode(
            episode=episode,
            weights=weights,
        )
        expected = sum(
            math.log(
                plan.level_at(level).probability_for(
                    action
                )
            )
            for level, action in enumerate(
                demonstration.actions
            )
        )

        actual = demonstration_log_likelihood(
            episode=episode,
            demonstration=demonstration,
            weights=weights,
        )

        self.assertAlmostEqual(actual, expected)

    def test_dataset_likelihood_sums_demonstrations(
        self,
    ) -> None:
        first_episode = make_episode("example-1")
        second_episode = make_episode("example-2")
        first_demonstration = TrajectoryDemonstration(
            sample_id="example-1",
            actions=("I", "A"),
        )
        second_demonstration = TrajectoryDemonstration(
            sample_id="example-2",
            actions=("A",),
        )
        weights = RewardWeights(
            information_gain=0.5,
            inspection_cost=0.5,
            answer_utility=2.0,
        )

        pairs = (
            (first_episode, first_demonstration),
            (second_episode, second_demonstration),
        )

        expected = (
            demonstration_log_likelihood(
                first_episode,
                first_demonstration,
                weights,
            )
            + demonstration_log_likelihood(
                second_episode,
                second_demonstration,
                weights,
            )
        )

        self.assertAlmostEqual(
            dataset_log_likelihood(
                pairs=pairs,
                weights=weights,
            ),
            expected,
        )

    def test_mean_likelihood_normalizes_by_action_count(
        self,
    ) -> None:
        episode = make_episode()
        first = TrajectoryDemonstration(
            sample_id=episode.sample_id,
            actions=("A",),
        )
        second = TrajectoryDemonstration(
            sample_id=episode.sample_id,
            actions=("I", "A"),
        )
        weights = RewardWeights(
            information_gain=0.5,
            inspection_cost=0.5,
            answer_utility=1.5,
        )
        pairs = (
            (episode, first),
            (episode, second),
        )

        total = dataset_log_likelihood(
            pairs=pairs,
            weights=weights,
        )
        mean = mean_action_log_likelihood(
            pairs=pairs,
            weights=weights,
        )

        self.assertAlmostEqual(
            mean,
            total / 3,
        )

    def test_extreme_scores_remain_numerically_stable(
        self,
    ) -> None:
        episode = make_episode()
        demonstration = TrajectoryDemonstration(
            sample_id=episode.sample_id,
            actions=("B",),
        )
        weights = RewardWeights(
            information_gain=0.0,
            inspection_cost=0.0,
            answer_utility=10_000.0,
        )

        log_likelihood = demonstration_log_likelihood(
            episode=episode,
            demonstration=demonstration,
            weights=weights,
        )

        self.assertTrue(
            math.isfinite(log_likelihood)
        )
        self.assertLess(log_likelihood, -1_000.0)

    def test_logged_policy_likelihood_is_cross_entropy(
        self,
    ) -> None:
        episode = make_episode()
        demonstration = LoggedPolicyDemonstration(
            sample_id=episode.sample_id,
            steps=(
                LoggedActionDistribution(
                    evidence_level=0,
                    actions=("I", "A", "B"),
                    probabilities=(0.7, 0.2, 0.1),
                ),
            ),
        )
        weights = RewardWeights(
            information_gain=1.0,
            inspection_cost=0.5,
            answer_utility=2.0,
        )
        plan = plan_episode(episode, weights)
        expected = sum(
            logged_probability
            * math.log(
                plan.level_at(0).probability_for(action)
            )
            for action, logged_probability in zip(
                demonstration.steps[0].actions,
                demonstration.steps[0].probabilities,
                strict=True,
            )
        )

        actual = logged_policy_log_likelihood(
            episode=episode,
            demonstration=demonstration,
            weights=weights,
        )

        self.assertAlmostEqual(actual, expected)

    def test_logged_policy_dataset_normalizes_by_states(
        self,
    ) -> None:
        episode = make_episode()
        demonstration = LoggedPolicyDemonstration(
            sample_id=episode.sample_id,
            steps=(
                LoggedActionDistribution(
                    evidence_level=0,
                    actions=("I", "A", "B"),
                    probabilities=(0.6, 0.3, 0.1),
                ),
                LoggedActionDistribution(
                    evidence_level=1,
                    actions=("I", "A", "B"),
                    probabilities=(0.2, 0.7, 0.1),
                ),
            ),
        )
        weights = RewardWeights(1.0, 0.5, 2.0)
        pairs = ((episode, demonstration),)

        total = logged_policy_dataset_log_likelihood(
            pairs=pairs,
            weights=weights,
        )
        mean = mean_logged_policy_log_likelihood(
            pairs=pairs,
            weights=weights,
        )

        self.assertAlmostEqual(mean, total / 2.0)

    def test_rejects_empty_dataset(self) -> None:
        weights = RewardWeights(
            information_gain=1.0,
            inspection_cost=1.0,
            answer_utility=1.0,
        )

        with self.assertRaisesRegex(
            ValueError,
            "dataset cannot be empty",
        ):
            dataset_log_likelihood(
                pairs=(),
                weights=weights,
            )

        with self.assertRaisesRegex(
            ValueError,
            "logged-policy dataset cannot be empty",
        ):
            logged_policy_dataset_log_likelihood(
                pairs=(),
                weights=weights,
            )

        with self.assertRaisesRegex(
            ValueError,
            "dataset cannot be empty",
        ):
            mean_action_log_likelihood(
                pairs=(),
                weights=weights,
            )


if __name__ == "__main__":
    unittest.main()
