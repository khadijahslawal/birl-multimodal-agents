import math
import unittest

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.planning import (
    action_features,
    plan_episode,
)
from birl_multimodal_agents.irl.schema import (
    EvidenceState,
    InferenceEpisode,
)


def make_episode() -> InferenceEpisode:
    return InferenceEpisode(
        sample_id="example-1",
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


class PlanningTests(unittest.TestCase):
    def test_action_features_distinguish_inspection_and_answer(
        self,
    ) -> None:
        episode = make_episode()

        inspect = action_features(
            episode=episode,
            evidence_level=0,
            action="I",
        )
        answer = action_features(
            episode=episode,
            evidence_level=0,
            action="B",
        )

        expected_information_gain = (
            episode.state_at(0).normalized_entropy
            - episode.state_at(1).normalized_entropy
        )

        self.assertAlmostEqual(
            inspect.information_gain,
            expected_information_gain,
        )
        self.assertEqual(inspect.inspection_cost, -1.0)
        self.assertEqual(inspect.answer_utility, 0.0)

        self.assertEqual(answer.information_gain, 0.0)
        self.assertEqual(answer.inspection_cost, 0.0)
        self.assertEqual(answer.answer_utility, 0.5)

    def test_action_features_reject_unavailable_action(
        self,
    ) -> None:
        episode = make_episode()

        with self.assertRaisesRegex(
            ValueError,
            "is unavailable at evidence level 2",
        ):
            action_features(
                episode=episode,
                evidence_level=2,
                action="I",
            )

    def test_terminal_values_use_answer_probabilities(
        self,
    ) -> None:
        episode = make_episode()
        weights = RewardWeights(
            information_gain=0.0,
            inspection_cost=0.0,
            answer_utility=2.0,
        )

        plan = plan_episode(
            episode=episode,
            weights=weights,
        )
        terminal = plan.level_at(2)

        self.assertAlmostEqual(
            terminal.score_for("A"),
            1.8,
        )
        self.assertAlmostEqual(
            terminal.score_for("B"),
            0.2,
        )

        expected_probability = 1.0 / (
            1.0 + math.exp(-1.6)
        )
        self.assertAlmostEqual(
            terminal.probability_for("A"),
            expected_probability,
        )

    def test_inspection_includes_optimal_future_value(
        self,
    ) -> None:
        episode = make_episode()
        weights = RewardWeights(
            information_gain=0.0,
            inspection_cost=0.0,
            answer_utility=2.0,
        )

        plan = plan_episode(
            episode=episode,
            weights=weights,
        )

        level_one = plan.level_at(1)
        self.assertAlmostEqual(
            level_one.score_for("I"),
            1.8,
        )
        self.assertAlmostEqual(
            level_one.score_for("A"),
            1.6,
        )

        level_zero = plan.level_at(0)
        self.assertAlmostEqual(
            level_zero.score_for("I"),
            1.8,
        )
        self.assertAlmostEqual(
            level_zero.score_for("A"),
            1.0,
        )

    def test_positive_cost_weight_penalizes_inspection(
        self,
    ) -> None:
        episode = make_episode()
        weights = RewardWeights(
            information_gain=0.0,
            inspection_cost=1.0,
            answer_utility=2.0,
        )

        plan = plan_episode(
            episode=episode,
            weights=weights,
        )
        level_one = plan.level_at(1)

        self.assertAlmostEqual(
            level_one.score_for("I"),
            0.8,
        )
        self.assertAlmostEqual(
            level_one.score_for("A"),
            1.6,
        )
        self.assertGreater(
            level_one.probability_for("A"),
            level_one.probability_for("I"),
        )

    def test_inverse_temperature_changes_probabilities_not_scores(
        self,
    ) -> None:
        episode = make_episode()
        weights = RewardWeights(
            information_gain=0.0,
            inspection_cost=0.0,
            answer_utility=2.0,
        )

        low_temperature_plan = plan_episode(
            episode=episode,
            weights=weights,
            inverse_temperature=0.5,
        )
        high_temperature_plan = plan_episode(
            episode=episode,
            weights=weights,
            inverse_temperature=3.0,
        )

        low_level = low_temperature_plan.level_at(2)
        high_level = high_temperature_plan.level_at(2)

        self.assertEqual(
            low_level.score_for("A"),
            high_level.score_for("A"),
        )
        self.assertGreater(
            high_level.probability_for("A"),
            low_level.probability_for("A"),
        )

    def test_rejects_invalid_inverse_temperature(
        self,
    ) -> None:
        episode = make_episode()
        weights = RewardWeights(
            information_gain=1.0,
            inspection_cost=1.0,
            answer_utility=1.0,
        )

        with self.assertRaisesRegex(
            ValueError,
            "must be positive",
        ):
            plan_episode(
                episode=episode,
                weights=weights,
                inverse_temperature=0.0,
            )

        with self.assertRaisesRegex(
            ValueError,
            "must be finite",
        ):
            plan_episode(
                episode=episode,
                weights=weights,
                inverse_temperature=float("nan"),
            )


if __name__ == "__main__":
    unittest.main()