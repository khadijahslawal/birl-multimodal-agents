import math
import unittest

from birl_multimodal_agents.models.scoring import (
    choice_probabilities_from_log_scores,
    prediction_from_choice_log_scores,
)


class ChoiceScoringTests(unittest.TestCase):
    def test_normalizes_log_scores(self) -> None:
        probabilities = choice_probabilities_from_log_scores(
            (2.0, 1.0, 0.0)
        )

        self.assertAlmostEqual(probabilities[0], 0.66524096)
        self.assertAlmostEqual(probabilities[1], 0.24472847)
        self.assertAlmostEqual(probabilities[2], 0.09003057)
        self.assertAlmostEqual(sum(probabilities), 1.0)

    def test_is_stable_for_large_scores(self) -> None:
        regular = choice_probabilities_from_log_scores(
            (2.0, 1.0, 0.0)
        )
        shifted = choice_probabilities_from_log_scores(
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
        probabilities = choice_probabilities_from_log_scores(
            (5.0, 5.0, 5.0, 5.0)
        )

        self.assertEqual(probabilities, (0.25, 0.25, 0.25, 0.25))

    def test_builds_model_prediction(self) -> None:
        prediction = prediction_from_choice_log_scores(
            (-1.0, 3.0, 0.5)
        )

        self.assertEqual(prediction.predicted_index, 1)
        self.assertEqual(prediction.raw_response, "B")
        self.assertEqual(len(prediction.probabilities), 3)

    def test_rejects_empty_scores(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            choice_probabilities_from_log_scores(())

    def test_rejects_non_finite_scores(self) -> None:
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
                    choice_probabilities_from_log_scores(
                        (0.0, invalid_score)
                    )


if __name__ == "__main__":
    unittest.main()