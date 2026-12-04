import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

from PIL import Image

from birl_multimodal_agents.data.schema import VStarExample
from birl_multimodal_agents.envs.config import EvidenceConfig, LevelConfig
from scripts.process_evidence_levels import generate_preview_validation


def make_example(
    root: Path,
    sample_id: str,
    category: Literal["direct_attributes", "relative_position"],
) -> VStarExample:
    image_path = root / f"{sample_id}.jpg"
    Image.new("RGB", (120, 80), "#7599b6").save(image_path)
    if category == "relative_position":
        target_objects = ("left object", "right object")
        target_boxes = (
            (5.0, 30.0, 10.0, 10.0),
            (100.0, 30.0, 10.0, 10.0),
        )
        options = ("left", "right")
    else:
        target_objects = ("object",)
        target_boxes = ((50.0, 30.0, 10.0, 10.0),)
        options = ("red", "blue", "green", "yellow")

    return VStarExample(
        sample_id=sample_id,
        category=category,
        image_path=image_path,
        target_objects=target_objects,
        bboxes_xy_wh=target_boxes,
        question="What is the answer?",
        options=options,
        answer_index=0,
    )


class EvidencePreviewValidationTests(unittest.TestCase):
    def test_generates_balanced_contact_sheet_and_metadata(self) -> None:
        config = EvidenceConfig(
            version="test-evidence-v1",
            level0=LevelConfig("full", 1.0, 48),
            level1=LevelConfig("target_union", 3.0, 96),
            level2=LevelConfig("target_union", 1.5, None),
            interpolation="bicubic",
        )

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            examples = [
                make_example(root, "attribute-1", "direct_attributes"),
                make_example(root, "attribute-2", "direct_attributes"),
                make_example(root, "relative-1", "relative_position"),
                make_example(root, "relative-2", "relative_position"),
            ]

            contact_sheet, metadata_path, metadata = generate_preview_validation(
                examples=examples,
                config=config,
                config_path=root / "evidence.yaml",
                output_root=root / "outputs",
                samples_per_category=1,
                seed=7,
            )

            self.assertTrue(contact_sheet.exists())
            self.assertTrue(metadata_path.exists())
            with Image.open(contact_sheet) as image:
                self.assertGreater(image.width, image.height // 2)

            saved_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(
                saved_metadata["dataset_selection"],
                {
                    "available_examples": 4,
                    "exclusion_manifest": None,
                },
            )
            self.assertEqual(
                saved_metadata["sampling"]["category_counts"],
                {"direct_attributes": 1, "relative_position": 1},
            )
            self.assertTrue(metadata["automated_validation"]["passed"])
            self.assertEqual(len(saved_metadata["examples"]), 2)

            for example_metadata in saved_metadata["examples"]:
                self.assertIn("target_objects", example_metadata)
                self.assertIn("correct_answer", example_metadata)
                self.assertEqual(set(example_metadata["levels"]), {"0", "1", "2"})
                for level_metadata in example_metadata["levels"].values():
                    self.assertIn("crop_xyxy", level_metadata)
                    self.assertIn("output_size", level_metadata)

    def test_one_target_relative_annotation_does_not_fail_visibility_check(self) -> None:
        config = EvidenceConfig(
            version="test-evidence-v1",
            level0=LevelConfig("full", 1.0, 48),
            level1=LevelConfig("target_union", 3.0, 96),
            level2=LevelConfig("target_union", 1.5, None),
            interpolation="bicubic",
        )

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            attribute_example = make_example(
                root,
                "attribute",
                "direct_attributes",
            )
            relative_example = make_example(
                root,
                "relative",
                "relative_position",
            )
            relative_example = VStarExample(
                sample_id=relative_example.sample_id,
                category=relative_example.category,
                image_path=relative_example.image_path,
                target_objects=("shovel",),
                bboxes_xy_wh=((90.0, 30.0, 10.0, 10.0),),
                question="Is the shovel left or right of the house?",
                options=relative_example.options,
                answer_index=relative_example.answer_index,
            )

            _, _, metadata = generate_preview_validation(
                examples=(attribute_example, relative_example),
                config=config,
                config_path=root / "evidence.yaml",
                output_root=root / "outputs",
                samples_per_category=1,
                seed=7,
            )

            relative_metadata = next(
                example
                for example in metadata["examples"]
                if example["category"] == "relative_position"
            )
            self.assertTrue(metadata["automated_validation"]["passed"])
            self.assertTrue(
                relative_metadata["manual_reference_object_review_required"]
            )
            self.assertEqual(metadata["manual_validation"]["status"], "pending")
            self.assertEqual(
                metadata["manual_validation"][
                    "unannotated_reference_object_samples"
                ],
                ["relative"],
            )


if __name__ == "__main__":
    unittest.main()
