import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from birl_multimodal_agents.data.vstar import load_exclusion_manifest


class VStarExclusionManifestTests(unittest.TestCase):
    def test_project_manifest_declares_expected_filtered_subset(self) -> None:
        project_root = Path(__file__).resolve().parents[1]
        manifest = load_exclusion_manifest(
            project_root / "configs/data/vstar_missing_reference_bbox.json"
        )

        self.assertEqual(manifest.reason, "missing_reference_bbox")
        self.assertEqual(len(manifest.sample_ids), 22)
        self.assertEqual(manifest.expected_raw_examples, 191)
        self.assertEqual(manifest.expected_filtered_examples, 169)
        self.assertIn("relative_position/sa_3222", manifest.sample_ids)
        self.assertIn("relative_position/sa_31784", manifest.sample_ids)

    def test_rejects_duplicate_sample_ids(self) -> None:
        values = {
            "manifest_version": 1,
            "reason": "test",
            "expected_raw_examples": 2,
            "expected_filtered_examples": 0,
            "sample_ids": ["sample", "sample"],
        }

        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "exclusions.json"
            path.write_text(json.dumps(values), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "contains duplicates"):
                load_exclusion_manifest(path)

    def test_rejects_inconsistent_expected_count(self) -> None:
        values = {
            "manifest_version": 1,
            "reason": "test",
            "expected_raw_examples": 2,
            "expected_filtered_examples": 2,
            "sample_ids": ["sample"],
        }

        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "exclusions.json"
            path.write_text(json.dumps(values), encoding="utf-8")

            with self.assertRaisesRegex(
                ValueError,
                "expected_filtered_examples should be 1",
            ):
                load_exclusion_manifest(path)


if __name__ == "__main__":
    unittest.main()
