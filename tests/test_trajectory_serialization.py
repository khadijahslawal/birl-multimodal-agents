import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from birl_multimodal_agents.data.schema import VStarExample
from birl_multimodal_agents.trajectories.collector import (
    CollectedRollout,
)
from birl_multimodal_agents.trajectories.schema import (
    ActionValue,
    AnswerUncertainty,
    EpisodeTrajectory,
    TrajectoryStep,
)
from birl_multimodal_agents.trajectories.serialization import (
    ROLLOUT_SCHEMA_VERSION,
    rollout_to_record,
    step_to_record,
    write_rollouts_jsonl,
)


def normalized_entropy(
    probabilities: tuple[float, ...],
) -> float:
    return -sum(
        probability * math.log(probability)
        for probability in probabilities
        if probability > 0.0
    ) / math.log(len(probabilities))


def make_uncertainty(
    probabilities: tuple[float, ...],
) -> AnswerUncertainty:
    predicted_index = max(
        range(len(probabilities)),
        key=probabilities.__getitem__,
    )
    ordered = sorted(probabilities, reverse=True)

    return AnswerUncertainty(
        predicted_index=predicted_index,
        probabilities=probabilities,
        top_probability=ordered[0],
        margin=ordered[0] - ordered[1],
        normalized_entropy=normalized_entropy(
            probabilities
        ),
        raw_response=chr(
            ord("A") + predicted_index
        ),
    )


def make_rollout(
    sample_id: str = "example-1",
) -> CollectedRollout:
    example = VStarExample(
        sample_id=sample_id,
        category="relative_position",
        image_path=Path(f"/dataset/{sample_id}.jpg"),
        target_objects=("left object", "right object"),
        bboxes_xy_wh=(
            (10.0, 30.0, 10.0, 10.0),
            (90.0, 30.0, 10.0, 10.0),
        ),
        question="Which side contains the target?",
        options=("left", "right"),
        answer_index=1,
    )

    inspect_step = TrajectoryStep(
        sample_id=sample_id,
        evidence_level=0,
        available_actions=("I", "A", "B"),
        answer_uncertainty=make_uncertainty(
            (0.55, 0.45)
        ),
        action_values=(
            ActionValue(
                action="I",
                score=2.0,
                probability=0.6,
            ),
            ActionValue(
                action="A",
                score=1.0,
                probability=0.3,
            ),
            ActionValue(
                action="B",
                score=0.0,
                probability=0.1,
            ),
        ),
        selected_action="I",
        terminal_correctness=None,
    )

    answer_step = TrajectoryStep(
        sample_id=sample_id,
        evidence_level=1,
        available_actions=("I", "A", "B"),
        answer_uncertainty=make_uncertainty(
            (0.2, 0.8)
        ),
        action_values=(
            ActionValue(
                action="I",
                score=0.0,
                probability=0.1,
            ),
            ActionValue(
                action="A",
                score=1.0,
                probability=0.2,
            ),
            ActionValue(
                action="B",
                score=3.0,
                probability=0.7,
            ),
        ),
        selected_action="B",
        terminal_correctness=True,
    )

    trajectory = EpisodeTrajectory(
        sample_id=sample_id,
        steps=(
            inspect_step,
            answer_step,
        ),
    )

    return CollectedRollout(
        example=example,
        trajectory=trajectory,
    )


class TrajectorySerializationTests(unittest.TestCase):
    def test_serializes_complete_rollout(self) -> None:
        record = rollout_to_record(make_rollout())

        self.assertEqual(
            record["schema_version"],
            ROLLOUT_SCHEMA_VERSION,
        )
        self.assertEqual(
            record["sample_id"],
            "example-1",
        )
        self.assertEqual(
            record["answer"],
            {
                "index": 1,
                "label": "B",
                "text": "right",
            },
        )

        trajectory = record["trajectory"]
        self.assertEqual(
            trajectory["inspection_count"],
            1,
        )
        self.assertEqual(
            trajectory["terminal_evidence_level"],
            1,
        )
        self.assertEqual(
            trajectory["selected_answer"],
            {
                "index": 1,
                "label": "B",
                "text": "right",
            },
        )
        self.assertTrue(trajectory["correct"])
        self.assertEqual(len(trajectory["steps"]), 2)

    def test_serializes_state_and_uncertainty(self) -> None:
        record = rollout_to_record(make_rollout())
        first_step = record["trajectory"]["steps"][0]

        self.assertEqual(
            first_step["state"],
            {
                "sample_id": "example-1",
                "category": "relative_position",
                "evidence_level": 0,
                "number_of_choices": 2,
                "inspections_taken": 0,
                "available_actions": [
                    "I",
                    "A",
                    "B",
                ],
            },
        )
        self.assertEqual(
            first_step["answer_uncertainty"][
                "probabilities"
            ],
            [0.55, 0.45],
        )
        self.assertEqual(
            first_step["answer_uncertainty"][
                "predicted_label"
            ],
            "A",
        )
        self.assertEqual(
            first_step["selected_action"],
            "I",
        )
        self.assertFalse(first_step["terminal"])
        self.assertIsNone(
            first_step["terminal_correctness"]
        )

    def test_serializes_action_scores_and_probabilities(
        self,
    ) -> None:
        record = rollout_to_record(make_rollout())
        action_values = record[
            "trajectory"
        ]["steps"][0]["action_values"]

        self.assertEqual(
            action_values,
            [
                {
                    "action": "I",
                    "score": 2.0,
                    "probability": 0.6,
                },
                {
                    "action": "A",
                    "score": 1.0,
                    "probability": 0.3,
                },
                {
                    "action": "B",
                    "score": 0.0,
                    "probability": 0.1,
                },
            ],
        )

    def test_step_rejects_negative_timestep(self) -> None:
        rollout = make_rollout()
        step = rollout.trajectory.steps[0]

        with self.assertRaisesRegex(
            ValueError,
            "timestep cannot be negative",
        ):
            step_to_record(
                step=step,
                example_options=rollout.example.options,
                category=rollout.example.category,
                timestep=-1,
            )

    def test_record_is_json_serializable(self) -> None:
        encoded = json.dumps(
            rollout_to_record(make_rollout())
        )
        decoded = json.loads(encoded)

        self.assertEqual(
            decoded["sample_id"],
            "example-1",
        )

    def test_streams_one_json_object_per_line(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            output_path = (
                Path(temporary_directory)
                / "nested"
                / "rollouts.jsonl"
            )

            count = write_rollouts_jsonl(
                rollouts=(
                    make_rollout("example-1"),
                    make_rollout("example-2"),
                ),
                output_path=output_path,
            )

            lines = output_path.read_text(
                encoding="utf-8"
            ).splitlines()

        self.assertEqual(count, 2)
        self.assertEqual(len(lines), 2)
        self.assertEqual(
            json.loads(lines[0])["sample_id"],
            "example-1",
        )
        self.assertEqual(
            json.loads(lines[1])["sample_id"],
            "example-2",
        )

    def test_append_preserves_existing_records(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            output_path = (
                Path(temporary_directory)
                / "rollouts.jsonl"
            )

            write_rollouts_jsonl(
                rollouts=(make_rollout("example-1"),),
                output_path=output_path,
            )
            write_rollouts_jsonl(
                rollouts=(make_rollout("example-2"),),
                output_path=output_path,
                append=True,
            )

            records = [
                json.loads(line)
                for line in output_path.read_text(
                    encoding="utf-8"
                ).splitlines()
            ]

        self.assertEqual(
            [
                record["sample_id"]
                for record in records
            ],
            ["example-1", "example-2"],
        )


if __name__ == "__main__":
    unittest.main()