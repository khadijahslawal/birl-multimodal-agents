import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from scripts.run_sequential_policy import (
    load_rollout_records,
    make_run_directory,
    parse_args,
    remaining_sample_ids,
    run,
    selected_sample_ids,
    summarize_rollout_records,
)


def make_record(
    sample_id: str,
    *,
    category: str = "relative_position",
    correct: bool,
    inspection_count: int,
) -> dict:
    return {
        "schema_version": "sequential-rollout-v1",
        "sample_id": sample_id,
        "category": category,
        "trajectory": {
            "correct": correct,
            "inspection_count": inspection_count,
            "terminal_evidence_level": (
                inspection_count
            ),
        },
    }


class SequentialPolicyCLITests(unittest.TestCase):
    def test_default_arguments_use_filtered_dataset(
        self,
    ) -> None:
        args = parse_args([])

        self.assertEqual(
            args.exclusion_manifest,
            Path(
                "configs/data/"
                "vstar_missing_reference_bbox.json"
            ),
        )
        self.assertFalse(args.resume)
        self.assertIsNone(args.limit)
        self.assertEqual(
            args.action_prompt_variant,
            "default",
        )

    def test_accepts_each_action_prompt_variant(self) -> None:
        for variant in (
            "default",
            "no_level_counter",
            "unnumbered_inspect",
            "answer_first",
            "confidence",
            "stated_cost_low",
            "stated_cost_high",
        ):
            with self.subTest(variant=variant):
                args = parse_args(
                    [
                        "--action-prompt-variant",
                        variant,
                    ]
                )
                self.assertEqual(
                    args.action_prompt_variant,
                    variant,
                )

    def test_selects_runtime_prefix(self) -> None:
        runtime = SimpleNamespace(
            examples=(
                SimpleNamespace(sample_id="example-1"),
                SimpleNamespace(sample_id="example-2"),
                SimpleNamespace(sample_id="example-3"),
            )
        )

        self.assertEqual(
            selected_sample_ids(runtime, limit=2),
            ("example-1", "example-2"),
        )

        with self.assertRaisesRegex(
            ValueError,
            "limit must be positive",
        ):
            selected_sample_ids(runtime, limit=0)

    def test_loads_and_validates_rollout_file(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = (
                Path(temporary_directory)
                / "rollouts.jsonl"
            )
            records = (
                make_record(
                    "example-1",
                    correct=True,
                    inspection_count=0,
                ),
                make_record(
                    "example-2",
                    correct=False,
                    inspection_count=2,
                ),
            )
            path.write_text(
                "".join(
                    json.dumps(record) + "\n"
                    for record in records
                ),
                encoding="utf-8",
            )

            loaded = load_rollout_records(path)

        self.assertEqual(
            [
                record["sample_id"]
                for record in loaded
            ],
            ["example-1", "example-2"],
        )

    def test_rejects_duplicate_resume_records(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            path = (
                Path(temporary_directory)
                / "rollouts.jsonl"
            )
            record = make_record(
                "duplicate",
                correct=True,
                inspection_count=0,
            )
            path.write_text(
                json.dumps(record)
                + "\n"
                + json.dumps(record)
                + "\n",
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "duplicate sample_id",
            ):
                load_rollout_records(path)

    def test_returns_remaining_ids_in_selection_order(
        self,
    ) -> None:
        existing = [
            make_record(
                "example-2",
                correct=True,
                inspection_count=1,
            )
        ]

        remaining = remaining_sample_ids(
            selected_ids=(
                "example-1",
                "example-2",
                "example-3",
            ),
            existing_records=existing,
        )

        self.assertEqual(
            remaining,
            ("example-1", "example-3"),
        )

    def test_rejects_incompatible_resume_file(self) -> None:
        existing = [
            make_record(
                "unselected-example",
                correct=True,
                inspection_count=0,
            )
        ]

        with self.assertRaisesRegex(
            ValueError,
            "incompatible with the current selection",
        ):
            remaining_sample_ids(
                selected_ids=("example-1",),
                existing_records=existing,
            )

    def test_summarizes_accuracy_and_inspections(
        self,
    ) -> None:
        records = [
            make_record(
                "example-1",
                category="direct_attributes",
                correct=True,
                inspection_count=0,
            ),
            make_record(
                "example-2",
                category="direct_attributes",
                correct=False,
                inspection_count=2,
            ),
            make_record(
                "example-3",
                category="relative_position",
                correct=True,
                inspection_count=1,
            ),
        ]

        summary = summarize_rollout_records(records)

        self.assertEqual(
            summary["overall"],
            {
                "count": 3,
                "accuracy": 2 / 3,
                "mean_inspections": 1.0,
            },
        )
        self.assertEqual(
            summary["by_inspection_count"]["2"],
            {
                "count": 1,
                "accuracy": 0.0,
                "mean_inspections": 2.0,
            },
        )
        self.assertEqual(
            summary["by_category"][
                "relative_position"
            ]["accuracy"],
            1.0,
        )

    def test_builds_deterministic_run_directory(self) -> None:
        run_directory = make_run_directory(
            output_dir=Path("outputs/trajectories"),
            evidence_version="vstar-evidence-v1",
            exclusion_manifest=Path(
                "configs/data/filter.json"
            ),
            action_prompt_variant="answer_first",
            limit=10,
        )

        self.assertEqual(
            run_directory,
            Path(
                "outputs/trajectories/"
                "qwen3_vl/"
                "vstar-evidence-v1/"
                "filter/"
                "greedy/"
                "answer_first/"
                "limit_10"
            ),
        )

    @patch(
        "scripts.run_sequential_policy."
        "VStarEvidenceRuntime.from_paths"
    )
    def test_run_records_variant_and_isolates_output(
        self,
        from_paths: MagicMock,
    ) -> None:
        runtime = MagicMock()
        runtime.examples = ()
        runtime.provider.config.version = "test-evidence-v1"
        from_paths.return_value = runtime

        with TemporaryDirectory() as directory:
            args = parse_args(
                [
                    "--output-dir",
                    directory,
                    "--action-prompt-variant",
                    "stated_cost_high",
                ]
            )
            rollout_path, summary_path, summary = run(args)

            self.assertEqual(
                rollout_path,
                Path(directory)
                / "qwen3_vl"
                / "test-evidence-v1"
                / "vstar_missing_reference_bbox"
                / "greedy"
                / "stated_cost_high"
                / "all"
                / "rollouts.jsonl",
            )
            self.assertTrue(summary_path.exists())

        self.assertEqual(
            summary["run"]["action_prompt_variant"],
            "stated_cost_high",
        )


if __name__ == "__main__":
    unittest.main()
