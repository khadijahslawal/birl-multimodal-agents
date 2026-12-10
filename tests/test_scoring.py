import math
import unittest

from birl_multimodal_agents.models.base import ModelPrediction
from birl_multimodal_agents.models.scoring import (
    action_values_from_log_scores,
    answer_uncertainty_from_prediction,
    choice_probabilities_from_log_scores,
    normalized_entropy,
    prediction_from_choice_log_scores,
    prediction_margin,
    probabilities_from_log_scores,
)


class ProbabilityScoringTests(unittest.TestCase):
    def test_normalizes_log_scores(self) -> None:
        probabilities = probabilities_from_log_scores(
            (2.0, 1.0, 0.0)
        )

        self.assertAlmostEqual(
            probabilities[0],
            0.66524096,
        )
        self.assertAlmostEqual(
            probabilities[1],
            0.24472847,
        )
        self.assertAlmostEqual(
            probabilities[2],
            0.09003057,
        )
        self.assertAlmostEqual(sum(probabilities), 1.0)

    def test_choice_wrapper_preserves_existing_behavior(self) -> None:
        self.assertEqual(
            choice_probabilities_from_log_scores(
                (2.0, 1.0, 0.0)
            ),
            probabilities_from_log_scores(
                (2.0, 1.0, 0.0)
            ),
        )

    def test_softmax_is_stable_for_large_scores(self) -> None:
        regular = probabilities_from_log_scores(
            (2.0, 1.0, 0.0)
        )
        shifted = probabilities_from_log_scores(
            (10_002.0, 10_001.0, 10_000.0)
        )

        for regular_probability, shifted_probability in zip(
            regular,
            shifted,
            strict=True,
        ):
            self.assertAlmostEqual(
                regular_probability,
                shifted_probability,
            )

    def test_equal_scores_produce_uniform_probabilities(self) -> None:
        probabilities = probabilities_from_log_scores(
            (5.0, 5.0, 5.0, 5.0)
        )

        self.assertEqual(
            probabilities,
            (0.25, 0.25, 0.25, 0.25),
        )

    def test_rejects_empty_or_non_finite_scores(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "cannot be empty",
        ):
            probabilities_from_log_scores(())

        for invalid_score in (
            math.nan,
            math.inf,
            -math.inf,
        ):
            with self.subTest(invalid_score=invalid_score):
                with self.assertRaisesRegex(
                    ValueError,
                    "only finite values",
                ):
                    probabilities_from_log_scores(
                        (0.0, invalid_score)
                    )


class AnswerScoringTests(unittest.TestCase):
    def test_builds_model_prediction(self) -> None:
        prediction = prediction_from_choice_log_scores(
            (-1.0, 3.0, 0.5)
        )

        self.assertEqual(prediction.predicted_index, 1)
        self.assertEqual(prediction.raw_response, "B")
        self.assertEqual(len(prediction.probabilities), 3)

    def test_computes_prediction_margin(self) -> None:
        self.assertAlmostEqual(
            prediction_margin((0.7, 0.2, 0.1)),
            0.5,
        )

    def test_normalized_entropy_has_expected_bounds(self) -> None:
        self.assertAlmostEqual(
            normalized_entropy((1.0, 0.0)),
            0.0,
        )
        self.assertAlmostEqual(
            normalized_entropy((0.5, 0.5)),
            1.0,
        )
        self.assertAlmostEqual(
            normalized_entropy(
                (0.25, 0.25, 0.25, 0.25)
            ),
            1.0,
        )

    def test_builds_answer_uncertainty(self) -> None:
        prediction = ModelPrediction(
            predicted_index=1,
            probabilities=(0.2, 0.7, 0.1),
            raw_response="B",
        )

        uncertainty = answer_uncertainty_from_prediction(
            prediction
        )

        self.assertEqual(uncertainty.predicted_index, 1)
        self.assertEqual(
            uncertainty.probabilities,
            (0.2, 0.7, 0.1),
        )
        self.assertEqual(uncertainty.top_probability, 0.7)
        self.assertAlmostEqual(uncertainty.margin, 0.5)
        self.assertEqual(uncertainty.raw_response, "B")

    def test_rejects_invalid_probability_vectors(self) -> None:
        invalid_vectors = (
            (),
            (0.8, 0.3),
            (1.1, -0.1),
            (math.nan, math.nan),
        )

        for probabilities in invalid_vectors:
            with self.subTest(probabilities=probabilities):
                with self.assertRaises(ValueError):
                    normalized_entropy(probabilities)


class ActionScoringTests(unittest.TestCase):
    def test_builds_action_values_in_available_action_order(
        self,
    ) -> None:
        action_values = action_values_from_log_scores(
            actions=("I", "A", "B"),
            log_scores=(0.0, 2.0, 1.0),
        )

        self.assertEqual(
            tuple(value.action for value in action_values),
            ("I", "A", "B"),
        )
        self.assertEqual(
            tuple(value.score for value in action_values),
            (0.0, 2.0, 1.0),
        )
        self.assertAlmostEqual(
            sum(value.probability for value in action_values),
            1.0,
        )
        self.assertEqual(
            max(
                action_values,
                key=lambda value: value.probability,
            ).action,
            "A",
        )

    def test_rejects_mismatched_action_and_score_counts(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "must have the same length",
        ):
            action_values_from_log_scores(
                actions=("I", "A", "B"),
                log_scores=(1.0, 0.0),
            )

    def test_rejects_empty_or_duplicate_actions(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "actions cannot be empty",
        ):
            action_values_from_log_scores(
                actions=(),
                log_scores=(),
            )

        with self.assertRaisesRegex(
            ValueError,
            "cannot contain duplicates",
        ):
            action_values_from_log_scores(
                actions=("I", "A", "A"),
                log_scores=(0.0, 1.0, 2.0),
            )


if __name__ == "__main__":
    unittest.main()