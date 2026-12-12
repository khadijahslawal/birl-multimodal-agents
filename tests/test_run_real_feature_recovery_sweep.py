import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from birl_multimodal_agents.irl.data import (
    ForcedEvidenceRecord,
)
from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from scripts.run_real_feature_recovery_sweep import (
    DEFAULT_TRUE_WEIGHT_SETTINGS,
    parse_args,
    recovery_sweep_run_name,
    run_real_feature_recovery_sweep,
    write_recovery_sweep_results,
)
from scripts.run_synthetic_recovery import (
    make_recovery_episodes,
)


def make_forced_records() -> tuple[
    ForcedEvidenceRecord,
    ...,
]:
    return tuple(
        ForcedEvidenceRecord(
            episode=episode,
            options=tuple(
                f"choice-{index}"
                for index in range(
                    episode.number_of_choices
                )
            ),
            answer_index=0,
        )
        for episode in make_recovery_episodes()
    )


class RealFeatureRecoverySweepTests(unittest.TestCase):
    @patch(
        "sys.argv",
        ["run_real_feature_recovery_sweep.py"],
    )
    def test_defaults_define_requested_coverage_study(
        self,
    ) -> None:
        args = parse_args()

        self.assertEqual(args.seeds, tuple(range(50)))
        self.assertEqual(args.rollouts_per_episode, 1)
        self.assertEqual(
            DEFAULT_TRUE_WEIGHT_SETTINGS[0],
            RewardWeights(12.0, 0.5, 5.0),
        )
        self.assertEqual(
            len(DEFAULT_TRUE_WEIGHT_SETTINGS), 3
        )
        self.assertNotIn(
            DEFAULT_TRUE_WEIGHT_SETTINGS[
                1
            ].information_gain,
            args.information_gain_grid,
        )
        self.assertNotIn(
            DEFAULT_TRUE_WEIGHT_SETTINGS[2].answer_utility,
            args.answer_utility_grid,
        )

    def test_summarizes_on_and_off_grid_recovery(
        self,
    ) -> None:
        candidates = (
            RewardWeights(0.0, 0.0, 1.0),
            RewardWeights(1.0, 0.5, 2.0),
            RewardWeights(2.0, 1.0, 3.0),
        )
        true_settings = (
            RewardWeights(1.0, 0.5, 2.0),
            RewardWeights(1.5, 0.75, 2.5),
        )

        summary, runs = run_real_feature_recovery_sweep(
            forced_records=make_forced_records(),
            candidates=candidates,
            true_weight_settings=true_settings,
            seeds=(3, 7, 11),
            rollouts_per_episode=1,
            inverse_temperature=1.0,
            credible_mass=0.9,
        )

        self.assertEqual(summary["run"]["seed_count"], 3)
        self.assertEqual(len(runs), 6)
        on_grid, off_grid = summary["scenarios"]
        self.assertTrue(on_grid["on_grid"])
        self.assertFalse(off_grid["on_grid"])
        self.assertIsNotNone(
            on_grid["exact_map_recovery_rate"]
        )
        self.assertIsNone(
            off_grid["exact_map_recovery_rate"]
        )

        for scenario in summary["scenarios"]:
            for name in (
                "information_gain",
                "inspection_cost",
                "answer_utility",
            ):
                coverage = scenario["coverage"]["marginal"][
                    name
                ]
                self.assertGreaterEqual(
                    coverage["rate"], 0.0
                )
                self.assertLessEqual(coverage["rate"], 1.0)
                self.assertGreaterEqual(
                    scenario["interval_width"][name][
                        "mean"
                    ],
                    0.0,
                )
                self.assertIn(
                    "bias",
                    scenario["bias_and_error"][
                        "posterior_mean_weights"
                    ][name],
                )

        with TemporaryDirectory() as directory:
            summary_path, runs_path = (
                write_recovery_sweep_results(
                    summary=summary,
                    runs=runs,
                    run_directory=Path(directory),
                )
            )
            loaded_summary = json.loads(
                summary_path.read_text(encoding="utf-8")
            )
            loaded_runs = tuple(
                json.loads(line)
                for line in runs_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            )

        self.assertEqual(loaded_summary, summary)
        self.assertEqual(len(loaded_runs), 6)

    def test_requires_one_episode_per_question(
        self,
    ) -> None:
        candidates = (
            RewardWeights(0.0, 0.0, 1.0),
            RewardWeights(1.0, 0.5, 2.0),
        )

        with self.assertRaisesRegex(
            ValueError,
            "one rollout per episode",
        ):
            run_real_feature_recovery_sweep(
                forced_records=make_forced_records(),
                candidates=candidates,
                true_weight_settings=(candidates[0],),
                seeds=(1,),
                rollouts_per_episode=2,
                inverse_temperature=1.0,
                credible_mass=0.9,
            )

    def test_run_name_is_deterministic(self) -> None:
        self.assertEqual(
            recovery_sweep_run_name(
                scenario_count=3,
                seed_count=50,
                inverse_temperature=1.0,
            ),
            "scenarios_3_seeds_50_beta_1_rollouts_1",
        )


if __name__ == "__main__":
    unittest.main()
