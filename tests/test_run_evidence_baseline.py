import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from birl_multimodal_agents.data.schema import VStarExample
from birl_multimodal_agents.envs.config import EvidenceConfig, LevelConfig
from birl_multimodal_agents.envs.evidence import EvidenceProvider
from birl_multimodal_agents.envs.runtime import VStarEvidenceRuntime
from birl_multimodal_agents.models.baselines import make_baseline
from scripts.run_evidence_baseline import (
    evaluate_baseline,
    level_selection_name,
    make_evidence_model,
    summarize_records,
)


def make_runtime(root: Path) -> VStarEvidenceRuntime:
    examples = []
    for sample_id, answer_index in (("example-1", 0), ("example-2", 1)):
        image_path = root / f"{sample_id}.jpg"
        Image.new("RGB", (120, 80), "#7599b6").save(image_path)
        examples.append(
            VStarExample(
                sample_id=sample_id,
                category="relative_position",
                image_path=image_path,
                target_objects=("left", "right"),
                bboxes_xy_wh=(
                    (10.0, 30.0, 10.0, 10.0),
                    (90.0, 30.0, 10.0, 10.0),
                ),
                question="Which side?",
                options=("left", "right"),
                answer_index=answer_index,
            )
        )

    config = EvidenceConfig(
        version="test-evidence-v1",
        level0=LevelConfig("full", 1.0, 48),
        level1=LevelConfig("target_union", 3.0, 96),
        level2=LevelConfig("target_union", 1.5, None),
        interpolation="bicubic",
    )
    return VStarEvidenceRuntime(examples, EvidenceProvider(config))


class EvidenceBaselineRunnerTests(unittest.TestCase):
    def test_level_selection_name_distinguishes_output_directories(self) -> None:
        self.assertEqual(
            level_selection_name((0, 1, 2)),
            "levels_0-1-2",
        )
        self.assertNotEqual(
            level_selection_name((0,)),
            level_selection_name((1,)),
        )

        with self.assertRaisesRegex(ValueError, "levels cannot be empty"):
            level_selection_name(())

    def test_summarizes_each_level_and_category_combination(self) -> None:
        records = [
            {
                "category": category,
                "evidence": {"level": level},
                "prediction": {"correct": correct},
            }
            for level, category, correct in (
                (0, "direct_attributes", True),
                (0, "relative_position", False),
                (1, "direct_attributes", False),
                (1, "relative_position", True),
            )
        ]

        metrics = summarize_records(records)

        self.assertEqual(
            metrics["by_level_and_category"],
            {
                "0": {
                    "direct_attributes": {"count": 1, "accuracy": 1.0},
                    "relative_position": {"count": 1, "accuracy": 0.0},
                },
                "1": {
                    "direct_attributes": {"count": 1, "accuracy": 0.0},
                    "relative_position": {"count": 1, "accuracy": 1.0},
                },
            },
        )

    def test_oracle_smoke_test_verifies_scoring_for_all_levels(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            runtime = make_runtime(Path(temporary_directory))

            records, metrics = evaluate_baseline(
                runtime=runtime,
                baseline=make_baseline("oracle", seed=42),
                levels=(0, 1, 2),
            )

        self.assertEqual(len(records), 6)
        self.assertEqual(metrics["overall"], {"count": 6, "accuracy": 1.0})
        self.assertTrue(all(record["prediction"]["correct"] for record in records))

    def test_random_baseline_is_reproducible_and_records_uncertainty(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            runtime = make_runtime(Path(temporary_directory))
            baseline = make_baseline("random", seed=7)

            first_records, _ = evaluate_baseline(
                runtime=runtime,
                baseline=baseline,
                levels=(0, 2),
                limit=1,
            )
            second_records, _ = evaluate_baseline(
                runtime=runtime,
                baseline=baseline,
                levels=(0, 2),
                limit=1,
            )

        self.assertEqual(first_records, second_records)
        self.assertEqual(len(first_records), 2)
        for record in first_records:
            prediction = record["prediction"]
            self.assertAlmostEqual(sum(prediction["probabilities"]), 1.0)
            self.assertIn("normalized_entropy", prediction)
            self.assertIn("margin", prediction)

    def test_rejects_invalid_levels_or_limit(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            runtime = make_runtime(Path(temporary_directory))
            baseline = make_baseline("random", seed=7)

            with self.assertRaisesRegex(ValueError, "levels cannot contain duplicates"):
                evaluate_baseline(runtime, baseline, levels=(0, 0))

            with self.assertRaisesRegex(ValueError, "limit must be positive"):
                evaluate_baseline(runtime, baseline, levels=(0,), limit=0)
    @patch("scripts.run_evidence_baseline.QwenVLModel.from_config")
    def test_constructs_qwen_backend_from_model_config(
        self,
        from_config,
    ) -> None:
        expected_model = object()
        from_config.return_value = expected_model

        project_root = Path(__file__).resolve().parents[1]
        model_config_path = (
            project_root / "configs/models/qwen3_vl_4b.yaml"
        )

        model = make_evidence_model(
            backend="qwen3_vl",
            seed=42,
            model_config_path=model_config_path,
        )

        self.assertIs(model, expected_model)

        loaded_config = from_config.call_args.args[0]
        self.assertEqual(
            loaded_config.model_id,
            "Qwen/Qwen3-VL-4B-Instruct",
        )
        self.assertEqual(
            loaded_config.revision,
            "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        )

if __name__ == "__main__":
    unittest.main()
