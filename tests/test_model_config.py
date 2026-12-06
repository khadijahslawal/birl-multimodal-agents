import unittest
from pathlib import Path
from typing import cast

from birl_multimodal_agents.models.config import (
    AttentionImplementation,
    ModelDType,
    QwenVLConfig,
    VisionProcessorConfig,
)


class QwenVLConfigTests(unittest.TestCase):
    def test_loads_project_qwen_config(self) -> None:
        project_root = Path(__file__).resolve().parents[1]

        config = QwenVLConfig.from_yaml(
            project_root / "configs/models/qwen3_vl_4b.yaml"
        )

        self.assertEqual(
            config.model_id,
            "Qwen/Qwen3-VL-4B-Instruct",
        )
        self.assertEqual(
            config.revision,
            "ebb281ec70b05090aa6165b016eac8ec08e71b17",
        )
        self.assertEqual(config.dtype, "bfloat16")
        self.assertEqual(config.device_map, "auto")
        self.assertEqual(config.attention_implementation, "sdpa")
        self.assertIsNone(config.processor.min_pixels)
        self.assertIsNone(config.processor.max_pixels)

    def test_rejects_invalid_processor_pixel_range(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "cannot exceed",
        ):
            VisionProcessorConfig(
                min_pixels=1000,
                max_pixels=500,
            )

    def test_rejects_invalid_dtype(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "Unsupported dtype",
        ):
            QwenVLConfig(
                model_id="Qwen/test",
                revision=None,
                dtype=cast(ModelDType, "int8"),
                device_map="auto",
                attention_implementation="sdpa",
                processor=VisionProcessorConfig(
                    min_pixels=None,
                    max_pixels=None,
                ),
            )

    def test_rejects_invalid_attention_implementation(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "Unsupported attention implementation",
        ):
            QwenVLConfig(
                model_id="Qwen/test",
                revision=None,
                dtype="bfloat16",
                device_map="auto",
                attention_implementation=cast(
                    AttentionImplementation,
                    "unknown",
                ),
                processor=VisionProcessorConfig(
                    min_pixels=None,
                    max_pixels=None,
                ),
            )


if __name__ == "__main__":
    unittest.main()
