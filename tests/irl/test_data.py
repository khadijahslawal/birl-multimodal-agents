import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from birl_multimodal_agents.irl.data import (
    load_forced_evidence_records,
    load_observed_inference_records,
)
from birl_multimodal_agents.irl.schema import (
    EvidenceState,
)


def make_prediction(
    level: int,
    probabilities: tuple[float, ...],
    category: str = "direct_attributes",
    options: tuple[str, ...] = ("left", "right"),
    answer_index: int = 0,
) -> dict:
    state = EvidenceState(
        evidence_level=level,
        answer_probabilities=probabilities,
    )

    return {
        "sample_id": "example-1",
        "category": category,
        "options": list(options),
        "answer": {
            "index": answer_index,
        },
        "evidence": {
            "level": level,
        },
        "prediction": {
            "probabilities": list(probabilities),
            "normalized_entropy": (
                state.normalized_entropy
            ),
        },
    }

def make_rollout(
    actions: tuple[str, ...] = ("I", "A"),
    probabilities: tuple[
        tuple[float, ...],
        ...,
    ] = (
        (0.5, 0.5),
        (0.8, 0.2),
        (0.9, 0.1),
    ),
) -> dict:
    terminal_action = actions[-1]
    correct = terminal_action == "A"

    steps = []
    for level, action in enumerate(actions):
        state = EvidenceState(
            evidence_level=level,
            answer_probabilities=probabilities[level],
        )
        terminal = level == len(actions) - 1
        alternative_probability = (
            0.3 / (len(state.available_actions) - 1)
        )

        steps.append(
            {
                "timestep": level,
                "state": {
                    "sample_id": "example-1",
                    "category": "direct_attributes",
                    "evidence_level": level,
                    "number_of_choices": 2,
                    "inspections_taken": level,
                    "available_actions": list(
                        state.available_actions
                    ),
                },
                "answer_uncertainty": {
                    "probabilities": list(
                        probabilities[level]
                    ),
                },
                "action_values": [
                    {
                        "action": available_action,
                        "probability": (
                            0.7
                            if available_action == action
                            else alternative_probability
                        ),
                    }
                    for available_action in (
                        state.available_actions
                    )
                ],
                "selected_action": action,
                "terminal": terminal,
                "terminal_correctness": (
                    correct if terminal else None
                ),
            }
        )

    return {
        "schema_version": "sequential-rollout-v1",
        "sample_id": "example-1",
        "category": "direct_attributes",
        "options": ["left", "right"],
        "answer": {
            "index": 0,
        },
        "trajectory": {
            "inspection_count": (
                len(actions) - 1
            ),
            "terminal_evidence_level": (
                len(actions) - 1
            ),
            "selected_answer": {
                "label": terminal_action,
            },
            "correct": correct,
            "steps": steps,
        },
    }

def write_jsonl(
    path: Path,
    records: list[dict],
) -> None:
    path.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )


class ForcedEvidenceDataTests(unittest.TestCase):
    def test_groups_unordered_levels_into_episode(
        self,
    ) -> None:
        records = [
            make_prediction(2, (0.9, 0.1)),
            make_prediction(0, (0.5, 0.5)),
            make_prediction(1, (0.8, 0.2)),
        ]

        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            write_jsonl(path, records)

            loaded = load_forced_evidence_records(
                path
            )

        self.assertEqual(len(loaded), 1)
        self.assertEqual(
            loaded[0].sample_id,
            "example-1",
        )
        self.assertEqual(
            tuple(
                state.evidence_level
                for state in loaded[0].episode.states
            ),
            (0, 1, 2),
        )
        self.assertEqual(
            loaded[0].episode.state_at(
                1
            ).answer_probabilities,
            (0.8, 0.2),
        )

    def test_rejects_duplicate_level(self) -> None:
        records = [
            make_prediction(0, (0.5, 0.5)),
            make_prediction(0, (0.6, 0.4)),
            make_prediction(1, (0.8, 0.2)),
            make_prediction(2, (0.9, 0.1)),
        ]

        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            write_jsonl(path, records)

            with self.assertRaisesRegex(
                ValueError,
                "duplicate evidence level 0",
            ):
                load_forced_evidence_records(path)

    def test_rejects_missing_level(self) -> None:
        records = [
            make_prediction(0, (0.5, 0.5)),
            make_prediction(2, (0.9, 0.1)),
        ]

        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            write_jsonl(path, records)

            with self.assertRaisesRegex(
                ValueError,
                r"missing evidence levels \[1\]",
            ):
                load_forced_evidence_records(path)

    def test_rejects_inconsistent_metadata(self) -> None:
        records = [
            make_prediction(0, (0.5, 0.5)),
            make_prediction(
                1,
                (0.8, 0.2),
                category="relative_position",
            ),
            make_prediction(2, (0.9, 0.1)),
        ]

        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            write_jsonl(path, records)

            with self.assertRaisesRegex(
                ValueError,
                "inconsistent category",
            ):
                load_forced_evidence_records(path)

    def test_rejects_inconsistent_entropy(self) -> None:
        records = [
            make_prediction(0, (0.5, 0.5)),
            make_prediction(1, (0.8, 0.2)),
            make_prediction(2, (0.9, 0.1)),
        ]
        records[1]["prediction"][
            "normalized_entropy"
        ] = 0.0

        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            write_jsonl(path, records)

            with self.assertRaisesRegex(
                ValueError,
                "does not match the probabilities",
            ):
                load_forced_evidence_records(path)

    def test_rejects_invalid_json(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "predictions.jsonl"
            path.write_text(
                '{"sample_id": invalid}\n',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(
                ValueError,
                "invalid JSON",
            ):
                load_forced_evidence_records(path)

    def test_joins_rollout_to_forced_evidence(
        self,
    ) -> None:
        predictions = [
            make_prediction(0, (0.5, 0.5)),
            make_prediction(1, (0.8, 0.2)),
            make_prediction(2, (0.9, 0.1)),
        ]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions_path = root / "predictions.jsonl"
            rollouts_path = root / "rollouts.jsonl"
            write_jsonl(predictions_path, predictions)
            write_jsonl(
                rollouts_path,
                [make_rollout()],
            )

            loaded = load_observed_inference_records(
                predictions_path=predictions_path,
                rollouts_path=rollouts_path,
            )

        self.assertEqual(len(loaded), 1)
        self.assertEqual(
            loaded[0].demonstration.actions,
            ("I", "A"),
        )
        self.assertTrue(
            loaded[0].terminal_correctness
        )
        self.assertEqual(
            len(
                loaded[0].policy_demonstration.steps
            ),
            2,
        )
        self.assertAlmostEqual(
            loaded[0].policy_demonstration.steps[
                0
            ].probability_for("I"),
            0.7,
        )
        self.assertEqual(
            loaded[0].pair,
            (
                loaded[0].episode,
                loaded[0].demonstration,
            ),
        )

    def test_rejects_missing_rollout(self) -> None:
        predictions = [
            make_prediction(0, (0.5, 0.5)),
            make_prediction(1, (0.8, 0.2)),
            make_prediction(2, (0.9, 0.1)),
        ]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions_path = root / "predictions.jsonl"
            rollouts_path = root / "rollouts.jsonl"
            write_jsonl(predictions_path, predictions)
            write_jsonl(rollouts_path, [])

            with self.assertRaisesRegex(
                ValueError,
                "missing rollouts",
            ):
                load_observed_inference_records(
                    predictions_path,
                    rollouts_path,
                )

    def test_rejects_duplicate_rollout(self) -> None:
        predictions = [
            make_prediction(0, (0.5, 0.5)),
            make_prediction(1, (0.8, 0.2)),
            make_prediction(2, (0.9, 0.1)),
        ]
        rollout = make_rollout()

        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions_path = root / "predictions.jsonl"
            rollouts_path = root / "rollouts.jsonl"
            write_jsonl(predictions_path, predictions)
            write_jsonl(
                rollouts_path,
                [rollout, rollout],
            )

            with self.assertRaisesRegex(
                ValueError,
                "duplicate rollout",
            ):
                load_observed_inference_records(
                    predictions_path,
                    rollouts_path,
                )

    def test_rejects_mismatched_rollout_metadata(
        self,
    ) -> None:
        predictions = [
            make_prediction(0, (0.5, 0.5)),
            make_prediction(1, (0.8, 0.2)),
            make_prediction(2, (0.9, 0.1)),
        ]
        rollout = make_rollout()
        rollout["category"] = "relative_position"

        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions_path = root / "predictions.jsonl"
            rollouts_path = root / "rollouts.jsonl"
            write_jsonl(predictions_path, predictions)
            write_jsonl(rollouts_path, [rollout])

            with self.assertRaisesRegex(
                ValueError,
                "category does not match",
            ):
                load_observed_inference_records(
                    predictions_path,
                    rollouts_path,
                )

    def test_rejects_mismatched_visited_probabilities(
        self,
    ) -> None:
        predictions = [
            make_prediction(0, (0.5, 0.5)),
            make_prediction(1, (0.8, 0.2)),
            make_prediction(2, (0.9, 0.1)),
        ]
        rollout = make_rollout()
        rollout["trajectory"]["steps"][0][
            "answer_uncertainty"
        ]["probabilities"] = [0.7, 0.3]

        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions_path = root / "predictions.jsonl"
            rollouts_path = root / "rollouts.jsonl"
            write_jsonl(predictions_path, predictions)
            write_jsonl(rollouts_path, [rollout])

            with self.assertRaisesRegex(
                ValueError,
                "do not match forced evidence",
            ):
                load_observed_inference_records(
                    predictions_path,
                    rollouts_path,
                )

    def test_rejects_inconsistent_trajectory_summary(
        self,
    ) -> None:
        predictions = [
            make_prediction(0, (0.5, 0.5)),
            make_prediction(1, (0.8, 0.2)),
            make_prediction(2, (0.9, 0.1)),
        ]
        rollout = make_rollout()
        rollout["trajectory"][
            "inspection_count"
        ] = 0

        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions_path = root / "predictions.jsonl"
            rollouts_path = root / "rollouts.jsonl"
            write_jsonl(predictions_path, predictions)
            write_jsonl(rollouts_path, [rollout])

            with self.assertRaisesRegex(
                ValueError,
                "inspection count",
            ):
                load_observed_inference_records(
                    predictions_path,
                    rollouts_path,
                )

    def test_rejects_mismatched_logged_policy_actions(
        self,
    ) -> None:
        predictions = [
            make_prediction(0, (0.5, 0.5)),
            make_prediction(1, (0.8, 0.2)),
            make_prediction(2, (0.9, 0.1)),
        ]
        rollout = make_rollout()
        rollout["trajectory"]["steps"][0][
            "action_values"
        ][0]["action"] = "A"
        rollout["trajectory"]["steps"][0][
            "action_values"
        ][1]["action"] = "I"

        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions_path = root / "predictions.jsonl"
            rollouts_path = root / "rollouts.jsonl"
            write_jsonl(predictions_path, predictions)
            write_jsonl(rollouts_path, [rollout])

            with self.assertRaisesRegex(
                ValueError,
                "logged policy actions",
            ):
                load_observed_inference_records(
                    predictions_path,
                    rollouts_path,
                )

if __name__ == "__main__":
    unittest.main()
