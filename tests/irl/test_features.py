import unittest

from birl_multimodal_agents.irl.features import (
    RewardFeatures,
    RewardWeights,
    answer_features,
    inspection_features,
    linear_reward,
)


class RewardFeatureTests(unittest.TestCase):
    def test_inspection_features_record_entropy_reduction(self) -> None:
        features = inspection_features(
            current_entropy=0.8,
            next_entropy=0.3,
        )

        self.assertAlmostEqual(
            features.information_gain,
            0.5,
        )
        self.assertEqual(features.inspection_cost, -1.0)
        self.assertEqual(features.answer_utility, 0.0)

    def test_information_gain_can_be_negative(self) -> None:
        features = inspection_features(
            current_entropy=0.2,
            next_entropy=0.6,
        )

        self.assertAlmostEqual(
            features.information_gain,
            -0.4,
        )

    def test_answer_features_use_correctness_probability(self) -> None:
        features = answer_features(
            correctness_probability=0.75,
        )

        self.assertEqual(features.information_gain, 0.0)
        self.assertEqual(features.inspection_cost, 0.0)
        self.assertEqual(features.answer_utility, 0.75)

    def test_linear_reward_uses_all_three_features(self) -> None:
        weights = RewardWeights(
            information_gain=2.0,
            inspection_cost=0.5,
            answer_utility=3.0,
        )
        features = RewardFeatures(
            information_gain=0.25,
            inspection_cost=-1.0,
            answer_utility=0.4,
        )

        reward = linear_reward(
            weights=weights,
            features=features,
        )

        self.assertAlmostEqual(reward, 1.2)

    def test_rejects_invalid_entropies(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "current_entropy must be between zero and one",
        ):
            inspection_features(
                current_entropy=1.1,
                next_entropy=0.5,
            )

        with self.assertRaisesRegex(
            ValueError,
            "next_entropy must be finite",
        ):
            inspection_features(
                current_entropy=0.5,
                next_entropy=float("nan"),
            )

    def test_rejects_invalid_correctness_probability(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "correctness_probability must be between zero and one",
        ):
            answer_features(
                correctness_probability=-0.1,
            )

    def test_rejects_nonfinite_features_and_weights(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "reward features must contain only finite values",
        ):
            RewardFeatures(
                information_gain=float("inf"),
                inspection_cost=-1.0,
                answer_utility=0.0,
            )

        with self.assertRaisesRegex(
            ValueError,
            "reward weights must contain only finite values",
        ):
            RewardWeights(
                information_gain=1.0,
                inspection_cost=float("nan"),
                answer_utility=1.0,
            )


if __name__ == "__main__":
    unittest.main()