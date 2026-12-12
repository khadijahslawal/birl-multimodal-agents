import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from birl_multimodal_agents.analysis.calibration import (
    CalibrationRecord,
    accuracy,
    bootstrap_intervals,
    brier_score,
    expected_calibration_error,
    load_calibration_records,
    maximum_calibration_error,
    negative_log_likelihood,
    reliability_bins,
    summarize_calibration,
)
from scripts.compute_calibration import (
    compute_calibration,
    default_output_dir,
    format_table,
    parse_args,
    write_results,
)


def record(probabilities, answer_index, level=0, sample_id="s", category="direct_attributes"):
    return CalibrationRecord(
        sample_id=sample_id,
        category=category,
        evidence_level=level,
        probabilities=probabilities,
        answer_index=answer_index,
    )


class CalibrationRecordTests(unittest.TestCase):
    def test_prediction_confidence_and_correctness(self) -> None:
        r = record((0.2, 0.7, 0.1), answer_index=1)
        self.assertEqual(r.predicted_index, 1)
        self.assertAlmostEqual(r.confidence, 0.7)
        self.assertTrue(r.correct)

    def test_ties_pick_first_index(self) -> None:
        self.assertEqual(record((0.5, 0.5), answer_index=1).predicted_index, 0)

    def test_rejects_invalid_probabilities(self) -> None:
        with self.assertRaises(ValueError):
            record((0.6, 0.6), answer_index=0)
        with self.assertRaises(ValueError):
            record((1.0, 0.0), answer_index=2)


class PointMetricTests(unittest.TestCase):
    def test_brier_perfect_and_uniform(self) -> None:
        self.assertAlmostEqual(brier_score([record((1.0, 0.0), 0)]), 0.0)
        self.assertAlmostEqual(brier_score([record((0.5, 0.5), 0)]), 0.5)
        self.assertAlmostEqual(brier_score([record((0.0, 1.0), 0)]), 2.0)

    def test_nll_uses_true_answer_and_clips(self) -> None:
        self.assertAlmostEqual(negative_log_likelihood([record((0.25, 0.75), 1)]), -math.log(0.75))
        self.assertAlmostEqual(
            negative_log_likelihood([record((1.0, 0.0), 1)], epsilon=1e-6),
            -math.log(1e-6),
        )

    def test_accuracy(self) -> None:
        records = [record((0.9, 0.1), 0), record((0.9, 0.1), 1)]
        self.assertAlmostEqual(accuracy(records), 0.5)


class BinningTests(unittest.TestCase):
    def setUp(self) -> None:
        # Two predictions at confidence 0.95 (one right), two at 0.65 (both right).
        self.records = [
            record((0.95, 0.05), 0),
            record((0.95, 0.05), 1),
            record((0.65, 0.35), 0),
            record((0.65, 0.35), 0),
        ]

    def test_equal_width_bins_and_ece(self) -> None:
        bins = reliability_bins(self.records, number_of_bins=10, scheme="equal_width")
        self.assertEqual([b.count for b in bins], [0, 0, 0, 0, 0, 0, 2, 0, 0, 2])
        # |1.0 - 0.65| * 0.5 + |0.5 - 0.95| * 0.5
        self.assertAlmostEqual(
            expected_calibration_error(self.records, 10, "equal_width"),
            0.5 * 0.35 + 0.5 * 0.45,
        )
        self.assertAlmostEqual(maximum_calibration_error(self.records, 10, "equal_width"), 0.45)

    def test_confidence_of_one_lands_in_last_bin(self) -> None:
        bins = reliability_bins([record((1.0, 0.0), 0)], number_of_bins=4)
        self.assertEqual(bins[-1].count, 1)

    def test_equal_mass_bins_split_evenly(self) -> None:
        bins = reliability_bins(self.records, number_of_bins=2, scheme="equal_mass")
        self.assertEqual([b.count for b in bins], [2, 2])
        self.assertAlmostEqual(bins[0].mean_confidence, 0.65)
        self.assertAlmostEqual(
            expected_calibration_error(self.records, 2, "equal_mass"),
            0.5 * 0.35 + 0.5 * 0.45,
        )

    def test_equal_mass_caps_bins_at_record_count(self) -> None:
        self.assertEqual(len(reliability_bins(self.records, 10, "equal_mass")), 4)

    def test_perfectly_calibrated_has_zero_ece(self) -> None:
        records = [record((0.5, 0.5), 0), record((0.5, 0.5), 1)]
        # Both predict index 0 at confidence 0.5; accuracy 0.5.
        self.assertAlmostEqual(expected_calibration_error(records), 0.0)


class SummaryAndBootstrapTests(unittest.TestCase):
    def test_summary_counts_confident_errors(self) -> None:
        records = [record((0.995, 0.005), 1), record((0.6, 0.4), 1), record((0.9, 0.1), 0)]
        summary = summarize_calibration(records, high_confidence_threshold=0.99)
        self.assertEqual(summary["error_count"], 2)
        self.assertEqual(summary["confident_errors"], 1)
        self.assertAlmostEqual(summary["mean_confidence_when_wrong"], (0.995 + 0.6) / 2)

    def test_bootstrap_is_deterministic_and_brackets_point(self) -> None:
        records = [record((0.8, 0.2), i % 2, sample_id=str(i)) for i in range(40)]
        first = bootstrap_intervals(records, {"accuracy": accuracy}, 200, seed=3)
        second = bootstrap_intervals(records, {"accuracy": accuracy}, 200, seed=3)
        self.assertEqual(first, second)
        low, high = first["accuracy"]
        self.assertLessEqual(low, accuracy(records))
        self.assertGreaterEqual(high, accuracy(records))


class ScriptTests(unittest.TestCase):
    def write_predictions(self, path: Path) -> None:
        rows = []
        for level in (0, 1):
            for index in range(6):
                probabilities = [0.9, 0.1] if level else [0.6, 0.4]
                rows.append(
                    {
                        "sample_id": f"q{index}",
                        "category": "direct_attributes" if index % 2 else "relative_position",
                        "evidence": {"level": level},
                        "prediction": {"probabilities": probabilities},
                        "answer": {"index": 0 if index < 4 else 1},
                    }
                )
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_end_to_end(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions = root / "predictions.jsonl"
            self.write_predictions(predictions)
            args = parse_args(["--predictions", str(predictions), "--bootstrap", "50"])
            records = load_calibration_records(predictions)
            self.assertEqual(len(records), 12)
            summary, reliability = compute_calibration(records, args)
            self.assertEqual(set(summary["metrics"]["by_level"]), {"0", "1"})
            self.assertIn("1/relative_position", summary["metrics"]["by_level_and_category"])
            self.assertAlmostEqual(summary["metrics"]["by_level"]["1"]["accuracy"], 4 / 6)
            self.assertIn("intervals", summary["metrics"]["by_level"]["0"])
            summary_path, reliability_path = write_results(root / "out", summary, reliability)
            self.assertTrue(summary_path.exists())
            self.assertEqual(len(reliability_path.read_text().splitlines()), len(reliability))
            self.assertIn("| 0 | 6 |", format_table(summary))

    def test_rejects_duplicate_records(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            row = {
                "sample_id": "q",
                "category": "c",
                "evidence": {"level": 0},
                "prediction": {"probabilities": [0.5, 0.5]},
                "answer": {"index": 0},
            }
            path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_calibration_records(path)

    def test_default_output_dir(self) -> None:
        self.assertEqual(
            default_output_dir(Path("outputs/baselines/qwen3_vl/v1/levels/predictions.jsonl")),
            Path("outputs/calibration/qwen3_vl/v1/levels"),
        )


if __name__ == "__main__":
    unittest.main()
