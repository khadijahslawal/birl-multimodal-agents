import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

from PIL import Image

from birl_multimodal_agents.data.schema import VStarExample
from birl_multimodal_agents.envs.config import (
    EvidenceConfig,
    Interpolation,
    LevelConfig,
)
from birl_multimodal_agents.envs.evidence import (
    EvidenceProvider,
    RESAMPLING_METHODS,
    resize_to_max_side,
    shift_box_inside_image,
)


def make_evidence_config(
    interpolation: str,
    version: str = "test-evidence-v1",
) -> EvidenceConfig:
    return EvidenceConfig(
        version=version,
        level0=LevelConfig(crop="full", context_scale=1.0, max_side=448),
        level1=LevelConfig(
            crop="target_union",
            context_scale=3.0,
            max_side=896,
        ),
        level2=LevelConfig(
            crop="target_union",
            context_scale=1.5,
            max_side=None,
        ),
        interpolation=cast(Interpolation, interpolation),
    )


class ResizeToMaxSideTests(unittest.TestCase):
    def test_downsamples_landscape_image_and_preserves_aspect_ratio(self) -> None:
        image = Image.new("RGB", (2000, 1000))

        resized = resize_to_max_side(
            image=image,
            max_side=500,
            resampling=Image.Resampling.BICUBIC,
        )

        self.assertEqual(resized.size, (500, 250))

    def test_does_not_upscale_small_image(self) -> None:
        image = Image.new("RGB", (200, 100))

        resized = resize_to_max_side(
            image=image,
            max_side=500,
            resampling=Image.Resampling.BICUBIC,
        )

        self.assertEqual(resized.size, image.size)
        self.assertIsNot(resized, image)

    def test_none_preserves_dimensions_and_returns_copy(self) -> None:
        image = Image.new("RGB", (200, 100))

        resized = resize_to_max_side(
            image=image,
            max_side=None,
            resampling=Image.Resampling.BICUBIC,
        )

        self.assertEqual(resized.size, image.size)
        self.assertIsNot(resized, image)

    def test_neither_dimension_becomes_zero(self) -> None:
        image = Image.new("RGB", (1, 1000))

        resized = resize_to_max_side(
            image=image,
            max_side=1,
            resampling=Image.Resampling.BICUBIC,
        )

        self.assertEqual(resized.size, (1, 1))

    def test_rejects_non_positive_max_side(self) -> None:
        image = Image.new("RGB", (200, 100))

        with self.assertRaisesRegex(ValueError, "max_side must be positive"):
            resize_to_max_side(
                image=image,
                max_side=0,
                resampling=Image.Resampling.BICUBIC,
            )


class ShiftBoxInsideImageTests(unittest.TestCase):
    def test_shifts_crop_inside_each_image_edge(self) -> None:
        cases = {
            "left": ((-20.0, 20.0, 40.0, 60.0), (0, 20, 60, 60)),
            "right": ((60.0, 20.0, 120.0, 60.0), (40, 20, 100, 60)),
            "top": ((20.0, -20.0, 60.0, 40.0), (20, 0, 60, 60)),
            "bottom": ((20.0, 60.0, 60.0, 120.0), (20, 40, 60, 100)),
        }

        for edge, (box, expected) in cases.items():
            with self.subTest(edge=edge):
                self.assertEqual(
                    shift_box_inside_image(box, image_size=(100, 100)),
                    expected,
                )

    def test_preserves_rounded_crop_dimensions(self) -> None:
        box = (-10.2, 70.4, 40.1, 110.2)
        requested_width = 52  # ceil(40.1) - floor(-10.2)
        requested_height = 41  # ceil(110.2) - floor(70.4)

        x1, y1, x2, y2 = shift_box_inside_image(
            box,
            image_size=(100, 100),
        )

        self.assertEqual((x2 - x1, y2 - y1), (requested_width, requested_height))

    def test_oversized_crop_becomes_full_image(self) -> None:
        crop = shift_box_inside_image(
            box=(-50.0, -25.0, 150.0, 125.0),
            image_size=(100, 80),
        )

        self.assertEqual(crop, (0, 0, 100, 80))

    def test_rejects_invalid_box_or_image_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "positive width and height"):
            shift_box_inside_image((10.0, 10.0, 10.0, 20.0), (100, 100))

        with self.assertRaisesRegex(ValueError, "dimensions must be positive"):
            shift_box_inside_image((10.0, 10.0, 20.0, 20.0), (0, 100))


class TargetCropBoundaryTests(unittest.TestCase):
    def test_targets_near_every_edge_remain_visible_with_full_context(self) -> None:
        config = make_evidence_config("bicubic")
        provider = EvidenceProvider(config)
        edge_boxes = {
            "left": (0.0, 35.0, 10.0, 10.0),
            "right": (90.0, 35.0, 10.0, 10.0),
            "top": (35.0, 0.0, 10.0, 10.0),
            "bottom": (35.0, 70.0, 10.0, 10.0),
        }

        with TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "edge-example.jpg"
            Image.new("RGB", (100, 80)).save(image_path)

            for edge, target_box in edge_boxes.items():
                with self.subTest(edge=edge):
                    example = VStarExample(
                        sample_id=f"test-{edge}",
                        category="direct_attributes",
                        image_path=image_path,
                        target_objects=("object",),
                        bboxes_xy_wh=(target_box,),
                        question="What is the object?",
                        options=("A", "B", "C", "D"),
                        answer_index=0,
                    )

                    observation = provider.make_observation(example, level=1)
                    crop_x1, crop_y1, crop_x2, crop_y2 = observation.crop_xyxy
                    target_x, target_y, target_width, target_height = target_box

                    self.assertLessEqual(crop_x1, target_x)
                    self.assertLessEqual(crop_y1, target_y)
                    self.assertGreaterEqual(crop_x2, target_x + target_width)
                    self.assertGreaterEqual(crop_y2, target_y + target_height)
                    self.assertEqual(
                        (crop_x2 - crop_x1, crop_y2 - crop_y1),
                        (30, 30),
                    )


class ConfigurableResamplingTests(unittest.TestCase):
    def test_resolves_every_supported_interpolation_method(self) -> None:
        expected_methods = {
            "nearest": Image.Resampling.NEAREST,
            "bilinear": Image.Resampling.BILINEAR,
            "bicubic": Image.Resampling.BICUBIC,
            "lanczos": Image.Resampling.LANCZOS,
        }

        for name, expected in expected_methods.items():
            with self.subTest(interpolation=name):
                provider = EvidenceProvider(make_evidence_config(name))

                self.assertEqual(provider.resampling, expected)
                self.assertEqual(RESAMPLING_METHODS[name], expected)

    def test_rejects_unsupported_interpolation_method(self) -> None:
        config = make_evidence_config("area")

        with self.assertRaisesRegex(
            ValueError,
            "Unsupported interpolation method: 'area'",
        ):
            EvidenceProvider(config)

    def test_interpolation_does_not_change_output_dimensions(self) -> None:
        image = Image.new("RGB", (2000, 1000))

        output_sizes = {
            resize_to_max_side(
                image=image,
                max_side=500,
                resampling=method,
            ).size
            for method in RESAMPLING_METHODS.values()
        }

        self.assertEqual(output_sizes, {(500, 250)})


class EvidenceConfigurationVersioningTests(unittest.TestCase):
    def test_rejects_empty_version(self) -> None:
        with self.assertRaisesRegex(ValueError, "version must not be empty"):
            make_evidence_config("bicubic", version="  ")

    def test_current_yaml_uses_v1(self) -> None:
        project_root = Path(__file__).resolve().parents[2]

        config = EvidenceConfig.from_yaml(
            project_root / "configs/evidence/vstar_v1.yaml"
        )

        self.assertEqual(config.version, "vstar-evidence-v1")

    def test_higher_resolution_config_changes_only_level_zero_size_and_version(self) -> None:
        evidence_dir = Path(__file__).resolve().parents[2] / "configs/evidence"
        control = EvidenceConfig.from_yaml(evidence_dir / "vstar_v1.yaml")
        treatment = EvidenceConfig.from_yaml(evidence_dir / "vstar_v1_level0_896.yaml")

        self.assertEqual(treatment.version, "vstar-evidence-v1-level0-896")
        self.assertEqual(
            treatment,
            replace(
                control,
                version=treatment.version,
                level0=replace(control.level0, max_side=896),
            ),
        )

    def test_every_level_records_the_config_version(self) -> None:
        config = make_evidence_config(
            "bicubic",
            version="test-evidence-v7",
        )
        provider = EvidenceProvider(config)

        with TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "example.jpg"
            Image.new("RGB", (100, 80)).save(image_path)
            example = VStarExample(
                sample_id="test-example",
                category="direct_attributes",
                image_path=image_path,
                target_objects=("object",),
                bboxes_xy_wh=((20.0, 20.0, 20.0, 20.0),),
                question="What is the object?",
                options=("A", "B", "C", "D"),
                answer_index=0,
            )

            observations = [
                provider.make_observation(example, level)
                for level in range(3)
            ]

        self.assertEqual(
            {observation.transform_version for observation in observations},
            {"test-evidence-v7"},
        )


if __name__ == "__main__":
    unittest.main()
