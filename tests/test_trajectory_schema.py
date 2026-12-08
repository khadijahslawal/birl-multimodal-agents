import math
import unittest

from birl_multimodal_agents.trajectories.schema import (
    ActionValue,
    AnswerUncertainty,
    TrajectoryStep,
    answer_action_codes,
    available_action_codes,
)


def normalized_entropy(
    probabilities: tuple[float, ...],
) -> float:
    entropy = -sum(
        probability * math.log(probability)
        for probability in probabilities
        if probability > 0.0
    )
    return entropy / math.log(len(probabilities))


def make_uncertainty(
    probabilities: tuple[float, ...] = (0.7, 0.3),
) -> AnswerUncertainty:
    ordered = sorted(probabilities, reverse=True)
    predicted_index = max(
        range(len(probabilities)),
        key=probabilities.__getitem__,
    )

    return AnswerUncertainty(
        predicted_index=predicted_index,
        probabilities=probabilities,
        top_probability=ordered[0],
        margin=ordered[0] - ordered[1],
        normalized_entropy=normalized_entropy(probabilities),
        raw_response=chr(ord("A") + predicted_index),
    )


def make_action_values(
    actions: tuple[str, ...],
) -> tuple[ActionValue, ...]:
    probability = 1.0 / len(actions)
    return tuple(
        ActionValue(
            action=action,
            score=float(index),
            probability=probability,
        )
        for index, action in enumerate(actions)
    )


class ActionCodeTests(unittest.TestCase):
    def test_returns_two_and_four_choice_answer_actions(self) -> None:
        self.assertEqual(
            answer_action_codes(2),
            ("A", "B"),
        )
        self.assertEqual(
            answer_action_codes(4),
            ("A", "B", "C", "D"),
        )

    def test_inspect_is_only_available_before_level_two(self) -> None:
        self.assertEqual(
            available_action_codes(0, 2),
            ("I", "A", "B"),
        )
        self.assertEqual(
            available_action_codes(1, 4),
            ("I", "A", "B", "C", "D"),
        )
        self.assertEqual(
            available_action_codes(2, 4),
            ("A", "B", "C", "D"),
        )

    def test_rejects_invalid_choice_counts(self) -> None:
        for choice_count in (0, 1, 5):
            with self.subTest(choice_count=choice_count):
                with self.assertRaisesRegex(
                    ValueError,
                    "between 2 and 4",
                ):
                    answer_action_codes(choice_count)

    def test_rejects_invalid_evidence_levels(self) -> None:
        for evidence_level in (-1, 3):
            with self.subTest(evidence_level=evidence_level):
                with self.assertRaisesRegex(
                    ValueError,
                    "must be 0, 1, or 2",
                ):
                    available_action_codes(
                        evidence_level=evidence_level,
                        number_of_choices=2,
                    )


class AnswerUncertaintyTests(unittest.TestCase):
    def test_accepts_consistent_uncertainty_statistics(self) -> None:
        uncertainty = make_uncertainty((0.7, 0.3))

        self.assertEqual(uncertainty.predicted_index, 0)
        self.assertEqual(uncertainty.top_probability, 0.7)
        self.assertAlmostEqual(uncertainty.margin, 0.4)

    def test_rejects_malformed_probability_vectors(self) -> None:
        invalid_vectors = (
            (),
            (0.8, 0.3),
            (1.1, -0.1),
            (math.nan, math.nan),
            (math.inf, 0.0),
        )

        for probabilities in invalid_vectors:
            with self.subTest(probabilities=probabilities):
                with self.assertRaises(ValueError):
                    AnswerUncertainty(
                        predicted_index=0,
                        probabilities=probabilities,
                        top_probability=1.0,
                        margin=1.0,
                        normalized_entropy=0.0,
                        raw_response="A",
                    )

    def test_rejects_prediction_index_outside_vector(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "predicted_index is outside",
        ):
            AnswerUncertainty(
                predicted_index=2,
                probabilities=(0.7, 0.3),
                top_probability=0.7,
                margin=0.4,
                normalized_entropy=normalized_entropy((0.7, 0.3)),
                raw_response="A",
            )

    def test_rejects_inconsistent_derived_statistics(self) -> None:
        valid_entropy = normalized_entropy((0.7, 0.3))

        invalid_cases = (
            {
                "top_probability": 0.6,
                "margin": 0.4,
                "normalized_entropy": valid_entropy,
            },
            {
                "top_probability": 0.7,
                "margin": 0.2,
                "normalized_entropy": valid_entropy,
            },
            {
                "top_probability": 0.7,
                "margin": 0.4,
                "normalized_entropy": 0.0,
            },
        )

        for invalid_case in invalid_cases:
            with self.subTest(invalid_case=invalid_case):
                with self.assertRaises(ValueError):
                    AnswerUncertainty(
                        predicted_index=0,
                        probabilities=(0.7, 0.3),
                        raw_response="A",
                        **invalid_case,
                    )


class TrajectoryStepTests(unittest.TestCase):
    def test_accepts_nonterminal_inspect_step(self) -> None:
        actions = available_action_codes(
            evidence_level=0,
            number_of_choices=2,
        )

        step = TrajectoryStep(
            sample_id="example-1",
            evidence_level=0,
            available_actions=actions,
            answer_uncertainty=make_uncertainty(),
            action_values=make_action_values(actions),
            selected_action="I",
            terminal_correctness=None,
        )

        self.assertEqual(step.selected_action, "I")
        self.assertIsNone(step.terminal_correctness)

    def test_accepts_terminal_answer_step(self) -> None:
        actions = available_action_codes(
            evidence_level=2,
            number_of_choices=2,
        )

        step = TrajectoryStep(
            sample_id="example-1",
            evidence_level=2,
            available_actions=actions,
            answer_uncertainty=make_uncertainty(),
            action_values=make_action_values(actions),
            selected_action="A",
            terminal_correctness=True,
        )

        self.assertEqual(step.selected_action, "A")
        self.assertTrue(step.terminal_correctness)

    def test_rejects_action_values_in_wrong_order(self) -> None:
        actions = ("I", "A", "B")

        with self.assertRaisesRegex(
            ValueError,
            "must match available_actions in order",
        ):
            TrajectoryStep(
                sample_id="example-1",
                evidence_level=0,
                available_actions=actions,
                answer_uncertainty=make_uncertainty(),
                action_values=make_action_values(
                    ("A", "I", "B")
                ),
                selected_action="I",
                terminal_correctness=None,
            )

    def test_rejects_missing_action_value(self) -> None:
        actions = ("I", "A", "B")

        with self.assertRaisesRegex(
            ValueError,
            "must match available_actions in order",
        ):
            TrajectoryStep(
                sample_id="example-1",
                evidence_level=0,
                available_actions=actions,
                answer_uncertainty=make_uncertainty(),
                action_values=make_action_values(("I", "A")),
                selected_action="I",
                terminal_correctness=None,
            )

    def test_rejects_unavailable_selected_action(self) -> None:
        actions = ("A", "B")

        with self.assertRaisesRegex(
            ValueError,
            "selected_action must be available",
        ):
            TrajectoryStep(
                sample_id="example-1",
                evidence_level=2,
                available_actions=actions,
                answer_uncertainty=make_uncertainty(),
                action_values=make_action_values(actions),
                selected_action="I",
                terminal_correctness=None,
            )

    def test_rejects_correctness_on_inspect(self) -> None:
        actions = ("I", "A", "B")

        with self.assertRaisesRegex(
            ValueError,
            "INSPECT cannot have terminal correctness",
        ):
            TrajectoryStep(
                sample_id="example-1",
                evidence_level=0,
                available_actions=actions,
                answer_uncertainty=make_uncertainty(),
                action_values=make_action_values(actions),
                selected_action="I",
                terminal_correctness=True,
            )

    def test_requires_correctness_on_answer(self) -> None:
        actions = ("A", "B")

        with self.assertRaisesRegex(
            ValueError,
            "answer actions must have terminal correctness",
        ):
            TrajectoryStep(
                sample_id="example-1",
                evidence_level=2,
                available_actions=actions,
                answer_uncertainty=make_uncertainty(),
                action_values=make_action_values(actions),
                selected_action="A",
                terminal_correctness=None,
            )


if __name__ == "__main__":
    unittest.main()