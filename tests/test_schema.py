import unittest

from birl_multimodal_agents.irl.schema import (
    EvidenceState,
    InferenceEpisode,
    LoggedActionDistribution,
    LoggedPolicyDemonstration,
    TrajectoryDemonstration,
)


def make_episode(
    number_of_choices: int = 4,
) -> InferenceEpisode:
    if number_of_choices == 2:
        probabilities = (
            (0.6, 0.4),
            (0.8, 0.2),
            (0.9, 0.1),
        )
    else:
        probabilities = (
            (0.4, 0.3, 0.2, 0.1),
            (0.7, 0.1, 0.1, 0.1),
            (0.85, 0.05, 0.05, 0.05),
        )

    return InferenceEpisode(
        sample_id="example-1",
        category="direct_attributes",
        states=tuple(
            EvidenceState(
                evidence_level=level,
                answer_probabilities=level_probabilities,
            )
            for level, level_probabilities in enumerate(
                probabilities
            )
        ),
    )


class InferenceSchemaTests(unittest.TestCase):
    def test_state_exposes_legal_actions_and_entropy(self) -> None:
        state = EvidenceState(
            evidence_level=0,
            answer_probabilities=(0.5, 0.5),
        )

        self.assertEqual(
            state.available_actions,
            ("I", "A", "B"),
        )
        self.assertAlmostEqual(
            state.normalized_entropy,
            1.0,
        )

        terminal_state = EvidenceState(
            evidence_level=2,
            answer_probabilities=(0.5, 0.5),
        )
        self.assertEqual(
            terminal_state.available_actions,
            ("A", "B"),
        )

    def test_state_returns_probability_for_answer_action(
        self,
    ) -> None:
        state = EvidenceState(
            evidence_level=1,
            answer_probabilities=(0.6, 0.3, 0.1),
        )

        self.assertEqual(
            state.probability_for("A"),
            0.6,
        )
        self.assertEqual(
            state.probability_for("C"),
            0.1,
        )

    def test_state_rejects_invalid_probabilities(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "between two and four",
        ):
            EvidenceState(
                evidence_level=0,
                answer_probabilities=(1.0,),
            )

        with self.assertRaisesRegex(
            ValueError,
            "must be finite",
        ):
            EvidenceState(
                evidence_level=0,
                answer_probabilities=(
                    float("nan"),
                    0.5,
                ),
            )

        with self.assertRaisesRegex(
            ValueError,
            "cannot be negative",
        ):
            EvidenceState(
                evidence_level=0,
                answer_probabilities=(-0.1, 1.1),
            )

        with self.assertRaisesRegex(
            ValueError,
            "must sum to one",
        ):
            EvidenceState(
                evidence_level=0,
                answer_probabilities=(0.4, 0.4),
            )

    def test_probability_lookup_rejects_invalid_actions(
        self,
    ) -> None:
        state = EvidenceState(
            evidence_level=0,
            answer_probabilities=(0.6, 0.4),
        )

        with self.assertRaisesRegex(
            ValueError,
            "INSPECT does not have",
        ):
            state.probability_for("I")

        with self.assertRaisesRegex(
            ValueError,
            "is unavailable",
        ):
            state.probability_for("C")

    def test_episode_requires_all_three_levels(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "exactly three evidence states",
        ):
            InferenceEpisode(
                sample_id="example-1",
                category="direct_attributes",
                states=(
                    EvidenceState(
                        evidence_level=0,
                        answer_probabilities=(0.5, 0.5),
                    ),
                ),
            )

    def test_episode_requires_consistent_choice_count(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "same number of answer choices",
        ):
            InferenceEpisode(
                sample_id="example-1",
                category="direct_attributes",
                states=(
                    EvidenceState(0, (0.5, 0.5)),
                    EvidenceState(1, (0.4, 0.3, 0.3)),
                    EvidenceState(2, (0.8, 0.2)),
                ),
            )

    def test_demonstration_records_stopping_depth(self) -> None:
        demonstration = TrajectoryDemonstration(
            sample_id="example-1",
            actions=("I", "I", "A"),
        )

        self.assertEqual(
            demonstration.inspection_count,
            2,
        )
        self.assertEqual(
            demonstration.terminal_evidence_level,
            2,
        )
        self.assertEqual(
            demonstration.terminal_action,
            "A",
        )

    def test_demonstration_requires_terminal_answer(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "must terminate with an answer",
        ):
            TrajectoryDemonstration(
                sample_id="example-1",
                actions=("I", "I"),
            )

        with self.assertRaisesRegex(
            ValueError,
            "only INSPECT may precede",
        ):
            TrajectoryDemonstration(
                sample_id="example-1",
                actions=("A", "B"),
            )

    def test_demonstration_validates_against_episode(
        self,
    ) -> None:
        binary_episode = make_episode(
            number_of_choices=2,
        )

        valid = TrajectoryDemonstration(
            sample_id="example-1",
            actions=("I", "B"),
        )
        valid.validate_for(binary_episode)

        unavailable_answer = TrajectoryDemonstration(
            sample_id="example-1",
            actions=("I", "C"),
        )
        with self.assertRaisesRegex(
            ValueError,
            "is unavailable at evidence level 1",
        ):
            unavailable_answer.validate_for(
                binary_episode
            )

        wrong_sample = TrajectoryDemonstration(
            sample_id="another-example",
            actions=("A",),
        )
        with self.assertRaisesRegex(
            ValueError,
            "sample IDs must match",
        ):
            wrong_sample.validate_for(binary_episode)

    def test_logged_policy_validates_against_episode(
        self,
    ) -> None:
        episode = make_episode(number_of_choices=2)
        demonstration = LoggedPolicyDemonstration(
            sample_id=episode.sample_id,
            steps=(
                LoggedActionDistribution(
                    evidence_level=0,
                    actions=("I", "A", "B"),
                    probabilities=(0.7, 0.2, 0.1),
                ),
                LoggedActionDistribution(
                    evidence_level=1,
                    actions=("I", "A", "B"),
                    probabilities=(0.2, 0.7, 0.1),
                ),
            ),
        )

        demonstration.validate_for(episode)
        self.assertAlmostEqual(
            demonstration.steps[0].probability_for("I"),
            0.7,
        )

    def test_logged_policy_rejects_invalid_distribution(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "must sum to one",
        ):
            LoggedActionDistribution(
                evidence_level=0,
                actions=("I", "A", "B"),
                probabilities=(0.5, 0.2, 0.1),
            )

        episode = make_episode(number_of_choices=2)
        mismatched = LoggedPolicyDemonstration(
            sample_id=episode.sample_id,
            steps=(
                LoggedActionDistribution(
                    evidence_level=0,
                    actions=("A", "B"),
                    probabilities=(0.5, 0.5),
                ),
            ),
        )
        with self.assertRaisesRegex(
            ValueError,
            "must match the actions available",
        ):
            mismatched.validate_for(episode)


if __name__ == "__main__":
    unittest.main()
