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
from scripts.run_real_feature_recovery import (
    parse_args,
    real_feature_recovery_run_name,
    run_real_feature_recovery,
    write_real_feature_recovery_results,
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


class RealFeatureRecoveryRunnerTests(unittest.TestCase):
    @patch(
        "sys.argv",
        ["run_real_feature_recovery.py"],
    )
    def test_defaults_match_real_inference_grid(
        self,
    ) -> None:
        args = parse_args()

        self.assertEqual(
            args.information_gain_grid,
            tuple(float(value) for value in range(21)),
        )
        self.assertEqual(
            args.answer_utility_grid,
            tuple(float(value) for value in range(11)),
        )
        self.assertEqual(args.rollouts_per_episode, 1)

    def test_recovers_and_serializes_known_weights(
        self,
    ) -> None:
        true_weights = RewardWeights(1.0, 0.5, 2.0)
        candidates = (
            RewardWeights(0.0, 0.0, 1.0),
            true_weights,
            RewardWeights(2.0, 1.0, 3.0),
        )

        summary, posterior = run_real_feature_recovery(
            forced_records=make_forced_records(),
            true_weights=true_weights,
            candidates=candidates,
            rollouts_per_episode=25,
            inverse_temperature=1.0,
            seed=17,
            credible_mass=0.9,
            top_points=3,
        )

        self.assertTrue(
            summary["recovery"]["map_exact_recovery"]
        )
        self.assertEqual(
            summary["recovery"]["true_weight_rank"],
            1,
        )
        self.assertTrue(
            all(
                interval["contains_true"]
                for interval in summary["recovery"][
                    "credible_intervals"
                ].values()
            )
        )

        with TemporaryDirectory() as directory:
            summary_path, posterior_path = (
                write_real_feature_recovery_results(
                    summary=summary,
                    posterior=posterior,
                    run_directory=Path(directory),
                )
            )
            loaded_summary = json.loads(
                summary_path.read_text(encoding="utf-8")
            )
            posterior_rows = tuple(
                json.loads(line)
                for line in posterior_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            )

        self.assertEqual(loaded_summary, summary)
        self.assertEqual(len(posterior_rows), 3)
        self.assertEqual(
            posterior_rows[0]["weights"],
            summary["recovery"]["map_weights"],
        )

    def test_run_name_is_deterministic(self) -> None:
        self.assertEqual(
            real_feature_recovery_run_name(
                true_weights=RewardWeights(8.0, 0.5, 5.0),
                inverse_temperature=1.0,
                seed=17,
                rollouts_per_episode=1,
            ),
            (
                "ig_8_cost_0p5_answer_5_beta_1_seed_17_rollouts_1"
            ),
        )


if __name__ == "__main__":
    unittest.main()
