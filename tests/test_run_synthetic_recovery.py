import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.posterior import (
    make_weight_grid,
)
from scripts.run_synthetic_recovery import (
    make_recovery_episodes,
    parse_args,
    run_synthetic_recovery,
    synthetic_run_name,
    write_recovery_summary,
)


class SyntheticRecoveryRunnerTests(unittest.TestCase):
    @patch(
        "sys.argv",
        ["run_synthetic_recovery.py"],
    )
    def test_default_arguments_create_27_point_grid(
        self,
    ) -> None:
        args = parse_args()

        candidates = make_weight_grid(
            information_gain_values=(
                args.information_gain_grid
            ),
            inspection_cost_values=(
                args.inspection_cost_grid
            ),
            answer_utility_values=(
                args.answer_utility_grid
            ),
        )

        self.assertEqual(
            args.answer_utility_grid,
            (1.0, 2.0, 3.0),
        )
        self.assertEqual(len(candidates), 27)

    def test_recovery_episodes_include_varied_tasks(
        self,
    ) -> None:
        episodes = make_recovery_episodes()

        self.assertEqual(len(episodes), 4)
        self.assertEqual(
            {
                episode.number_of_choices
                for episode in episodes
            },
            {2, 4},
        )

        information_gain_signs = {
            (
                episode.state_at(0).normalized_entropy
                - episode.state_at(1).normalized_entropy
            )
            > 0.0
            for episode in episodes
        }
        self.assertEqual(
            information_gain_signs,
            {False, True},
        )

    def test_runner_recovers_and_writes_true_weights(
        self,
    ) -> None:
        true_weights = RewardWeights(
            information_gain=1.0,
            inspection_cost=0.5,
            answer_utility=2.0,
        )
        candidates = make_weight_grid(
            information_gain_values=(0.0, 1.0, 2.0),
            inspection_cost_values=(0.0, 0.5, 1.0),
            answer_utility_values=(1.0, 2.0, 3.0),
        )

        summary = run_synthetic_recovery(
            true_weights=true_weights,
            candidates=candidates,
            rollouts_per_episode=50,
            inverse_temperature=1.0,
            seed=17,
        )

        self.assertTrue(
            summary["recovery"]["map_exact_recovery"]
        )
        self.assertEqual(
            summary["recovery"]["true_weight_rank"],
            1,
        )
        self.assertGreater(
            summary["recovery"][
                "true_weight_probability"
            ],
            0.9,
        )
        self.assertEqual(
            summary["run"]["demonstration_count"],
            200,
        )
        self.assertEqual(
            summary["run"]["grid_size"],
            27,
        )

        with TemporaryDirectory() as temporary_directory:
            output_path = (
                Path(temporary_directory)
                / "summary.json"
            )
            written_path = write_recovery_summary(
                summary=summary,
                output_path=output_path,
            )
            loaded = json.loads(
                written_path.read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(loaded, summary)

    def test_runner_requires_true_weights_in_grid(
        self,
    ) -> None:
        true_weights = RewardWeights(
            information_gain=1.0,
            inspection_cost=0.5,
            answer_utility=2.0,
        )
        candidates = make_weight_grid(
            information_gain_values=(0.0,),
            inspection_cost_values=(0.0,),
            answer_utility_values=(1.0,),
        )

        with self.assertRaisesRegex(
            ValueError,
            "true weights must be present",
        ):
            run_synthetic_recovery(
                true_weights=true_weights,
                candidates=candidates,
                rollouts_per_episode=5,
                inverse_temperature=1.0,
                seed=17,
            )

    def test_run_name_is_deterministic(self) -> None:
        weights = RewardWeights(
            information_gain=1.0,
            inspection_cost=0.5,
            answer_utility=2.0,
        )

        name = synthetic_run_name(
            true_weights=weights,
            inverse_temperature=1.0,
            seed=17,
            rollouts_per_episode=50,
        )

        self.assertEqual(
            name,
            (
                "ig_1_cost_0p5_answer_2"
                "_beta_1_seed_17_rollouts_50"
            ),
        )


if __name__ == "__main__":
    unittest.main()
