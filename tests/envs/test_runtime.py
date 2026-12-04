import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from birl_multimodal_agents.data.schema import VStarExample
from birl_multimodal_agents.envs.config import EvidenceConfig, LevelConfig
from birl_multimodal_agents.envs.evidence import EvidenceProvider
from birl_multimodal_agents.envs.runtime import VStarEvidenceRuntime


def make_example(root: Path, sample_id: str) -> VStarExample:
    image_path = root / f"{sample_id}.jpg"
    Image.new("RGB", (120, 80), "#7599b6").save(image_path)
    return VStarExample(
        sample_id=sample_id,
        category="direct_attributes",
        image_path=image_path,
        target_objects=("object",),
        bboxes_xy_wh=((50.0, 30.0, 10.0, 10.0),),
        question="What is the object?",
        options=("A", "B", "C", "D"),
        answer_index=0,
    )


def make_provider() -> EvidenceProvider:
    config = EvidenceConfig(
        version="test-evidence-v1",
        level0=LevelConfig("full", 1.0, 48),
        level1=LevelConfig("target_union", 3.0, 96),
        level2=LevelConfig("target_union", 1.5, None),
        interpolation="bicubic",
    )
    return EvidenceProvider(config)


class VStarEvidenceRuntimeTests(unittest.TestCase):
    def test_generates_requested_level_for_every_example(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runtime = VStarEvidenceRuntime(
                examples=(
                    make_example(root, "example-1"),
                    make_example(root, "example-2"),
                ),
                provider=make_provider(),
            )

            items = list(runtime.iter_level(level=1))

        self.assertEqual(len(runtime), 2)
        self.assertEqual(
            [item.example.sample_id for item in items],
            ["example-1", "example-2"],
        )
        self.assertTrue(all(item.observation.level == 1 for item in items))
        self.assertTrue(
            all(
                item.observation.transform_version == "test-evidence-v1"
                for item in items
            )
        )

    def test_looks_up_one_example_and_generates_an_observation(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runtime = VStarEvidenceRuntime(
                examples=(make_example(root, "example-1"),),
                provider=make_provider(),
            )

            item = runtime.make_item("example-1", level=2)

        self.assertEqual(item.example.sample_id, "example-1")
        self.assertEqual(item.observation.sample_id, "example-1")
        self.assertEqual(item.observation.level, 2)

    def test_rejects_unknown_sample_or_level(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runtime = VStarEvidenceRuntime(
                examples=(make_example(root, "example-1"),),
                provider=make_provider(),
            )

            with self.assertRaisesRegex(KeyError, "Unknown V\\*Bench sample ID"):
                runtime.make_item("missing", level=0)

            with self.assertRaisesRegex(ValueError, "Unknown evidence level"):
                list(runtime.iter_level(level=3))

    def test_rejects_empty_or_duplicate_examples(self) -> None:
        provider = make_provider()

        with self.assertRaisesRegex(ValueError, "examples cannot be empty"):
            VStarEvidenceRuntime(examples=(), provider=provider)

        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(root, "duplicate")

            with self.assertRaisesRegex(ValueError, "sample IDs must be unique"):
                VStarEvidenceRuntime(
                    examples=(example, example),
                    provider=provider,
                )


if __name__ == "__main__":
    unittest.main()
