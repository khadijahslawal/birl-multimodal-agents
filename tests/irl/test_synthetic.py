import random
import unittest

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.schema import (
    EvidenceState,
    InferenceEpisode,
)
from birl_multimodal_agents.irl.synthetic import (
    sample_demonstration,
    sample_demonstration_dataset,
)


def make_episode(
    sample_id: str,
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
                answer_probabilities=(0.9, 0.1),
            ),
            EvidenceState(
                evidence_level=2,
                answer_probabilities=(0.99, 0.01),
            ),
        ),
    )


class SyntheticDemonstrationTests(unittest.TestCase):
    def test_high_utility_policy_inspects_then_answers(
        self,
    ) -> None:
        episode = make_episode("example-1")
        weights = RewardWeights(
            information_gain=0.0,
            inspection_cost=0.0,
            answer_utility=100.0,
        )

        demonstration = sample_demonstration(
            episode=episode,
            weights=weights,
            rng=random.Random(7),
        )

        self.assertEqual(
            demonstration.actions,
            ("I", "I", "A"),
        )

    def test_sampling_is_reproducible(self) -> None:
        episodes = (
            make_episode("example-1"),
            make_episode("example-2"),
        )
        weights = RewardWeights(
            information_gain=1.0,
            inspection_cost=0.5,
            answer_utility=2.0,
        )

        first = sample_demonstration_dataset(
            episodes=episodes,
            weights=weights,
            rollouts_per_episode=10,
            seed=19,
        )
        second = sample_demonstration_dataset(
            episodes=episodes,
            weights=weights,
            rollouts_per_episode=10,
            seed=19,
        )

        first_actions = tuple(
            demonstration.actions
            for _, demonstration in first
        )
        second_actions = tuple(
            demonstration.actions
            for _, demonstration in second
        )

        self.assertEqual(
            first_actions,
            second_actions,
        )

    def test_dataset_contains_requested_valid_rollouts(
        self,
    ) -> None:
        episodes = (
            make_episode("example-1"),
            make_episode("example-2"),
            make_episode("example-3"),
        )
        weights = RewardWeights(
            information_gain=0.75,
            inspection_cost=0.4,
            answer_utility=2.5,
        )

        pairs = sample_demonstration_dataset(
            episodes=episodes,
            weights=weights,
            rollouts_per_episode=4,
            seed=42,
        )

        self.assertEqual(len(pairs), 12)

        for episode, demonstration in pairs:
            demonstration.validate_for(episode)
            self.assertEqual(
                episode.sample_id,
                demonstration.sample_id,
            )
            self.assertNotEqual(
                demonstration.terminal_action,
                "I",
            )

    def test_rejects_invalid_dataset_arguments(
        self,
    ) -> None:
        weights = RewardWeights(
            information_gain=1.0,
            inspection_cost=1.0,
            answer_utility=1.0,
        )

        with self.assertRaisesRegex(
            ValueError,
            "episodes cannot be empty",
        ):
            sample_demonstration_dataset(
                episodes=(),
                weights=weights,
            )

        with self.assertRaisesRegex(
            ValueError,
            "must be a positive integer",
        ):
            sample_demonstration_dataset(
                episodes=(make_episode("example-1"),),
                weights=weights,
                rollouts_per_episode=0,
            )

        with self.assertRaisesRegex(
            ValueError,
            "must be a positive integer",
        ):
            sample_demonstration_dataset(
                episodes=(make_episode("example-1"),),
                weights=weights,
                rollouts_per_episode=True,
            )


if __name__ == "__main__":
    unittest.main()