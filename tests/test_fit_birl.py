import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from scripts.fit_birl import (
    parse_args,
    real_run_name,
    run_real_inference,
    write_real_inference_results,
)
from tests.irl.test_evaluation import make_record


class FitBIRLRunnerTests(unittest.TestCase):
    @patch("sys.argv", ["fit_birl.py"])
    def test_default_grid_is_broad_enough_for_real_fit(
        self,
    ) -> None:
        args = parse_args()

        self.assertEqual(
            args.information_gain_grid,
            tuple(float(value) for value in range(21)),
        )
        self.assertIn(0.0, args.inspection_cost_grid)
        self.assertEqual(
            args.answer_utility_grid,
            tuple(float(value) for value in range(11)),
        )

    def test_runs_both_likelihoods_with_holdout(self) -> None:
        records = tuple(
            make_record(
                sample_id=f"attribute-{index}",
                category="direct_attributes",
            )
            for index in range(4)
        ) + tuple(
            make_record(
                sample_id=f"position-{index}",
                category="relative_position",
                terminal_action=(
                    "B" if index == 0 else "A"
                ),
            )
            for index in range(4)
        )
        candidates = (
            RewardWeights(0.0, 0.0, 0.0),
            RewardWeights(1.0, 0.5, 2.0),
            RewardWeights(2.0, 1.0, 3.0),
        )

        summary, posteriors = run_real_inference(
            records=records,
            candidates=candidates,
            likelihoods=("hard", "soft"),
            inverse_temperature=1.0,
            test_fraction=0.25,
            split_seed=7,
            credible_mass=0.9,
            top_points=2,
        )

        self.assertEqual(set(posteriors), {"hard", "soft"})
        self.assertEqual(
            summary["data"]["test"]["overall"]["count"],
            2,
        )
        self.assertEqual(
            len(
                summary["fits"]["hard"][
                    "top_posterior_points"
                ]
            ),
            2,
        )
        self.assertIn(
            "hard_mean_action_log_likelihood",
            summary["fits"]["soft"]["evaluation"][
                "test"
            ],
        )

        with TemporaryDirectory() as directory:
            summary_path, posterior_paths = (
                write_real_inference_results(
                    summary=summary,
                    posteriors=posteriors,
                    run_directory=Path(directory),
                )
            )
            loaded = json.loads(
                summary_path.read_text(encoding="utf-8")
            )
            posterior_lines = tuple(
                path.read_text(encoding="utf-8").splitlines()
                for path in posterior_paths
            )

        self.assertEqual(loaded, summary)
        self.assertEqual(len(posterior_paths), 2)
        self.assertTrue(
            all(len(lines) == 3 for lines in posterior_lines)
        )

    def test_run_name_is_deterministic(self) -> None:
        self.assertEqual(
            real_run_name(
                likelihood="both",
                inverse_temperature=1.0,
                split_seed=42,
                test_fraction=0.2,
            ),
            "both_beta_1_seed_42_test_0p2",
        )


if __name__ == "__main__":
    unittest.main()
