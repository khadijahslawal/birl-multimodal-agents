import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from birl_multimodal_agents.trajectories.collector import (CollectedRollout)
from birl_multimodal_agents.trajectories.schema import (ANSWER_ACTION_CODES, TrajectoryStep)


ROLLOUT_SCHEMA_VERSION = "sequential-rollout-v1"

def rollout_to_record(
        rollout: CollectedRollout,
) -> dict[str, Any]:
    """
    Convert one collected rollout to a JSON-safe record.
    """
    example = rollout.example
    trajectory = rollout.trajectory
    terminal_step = trajectory.terminal_step
    terminal_action = terminal_step.selected_action

    if terminal_action not in ANSWER_ACTION_CODES:
        raise ValueError(
            "terminal trajectory action must be an answer"
        )

    terminal_answer_index = ANSWER_ACTION_CODES.index(
        terminal_action
    )

    return {
        "schema_version": ROLLOUT_SCHEMA_VERSION,
        "sample_id": example.sample_id,
        "category": example.category,
        "source_image": str(example.image_path),
        "question": example.question,
        "options": list(example.options),
        "answer": {
            "index": example.answer_index,
            "label": ANSWER_ACTION_CODES[
                example.answer_index
            ],
            "text": example.options[
                example.answer_index
            ],
        },
        "trajectory": {
            "inspection_count": (
                trajectory.inspection_count
            ),
            "terminal_evidence_level": (
                terminal_step.evidence_level
            ),
            "selected_answer": {
                "index": terminal_answer_index,
                "label": terminal_action,
                "text": example.options[terminal_answer_index]
            },
            "correct": (trajectory.terminal_correctness),
            "steps": [
                step_to_record(
                    step=step,
                    example_options=example.options,
                    category=example.category,
                    timestep=timestep,
                )
                for timestep, step in enumerate(trajectory.steps)
            ],
        },
    }

def step_to_record(
        step: TrajectoryStep,
        example_options: tuple[str, ...],
        category: str,
        timestep: int,
) -> dict[str, Any]:
    """
    Convert one trajectory decision to a JSON-safe record.
    """
    if timestep < 0:
        raise ValueError("timestep cannot be negative")

    uncertainty = step.answer_uncertainty
    predicted_label = ANSWER_ACTION_CODES[uncertainty.predicted_index]

    return {
        "timestep": timestep,
        "state": {
            "sample_id": step.sample_id,
            "category": category,
            "evidence_level": step.evidence_level,
            "number_of_choices": len(example_options),
            "inspections_taken": timestep,
            "available_actions": list(
                step.available_actions
            ),
        },
        "answer_uncertainty": {
            "predicted_index": (
                uncertainty.predicted_index
            ),
            "predicted_label": predicted_label,
            "predicted_text": example_options[
                uncertainty.predicted_index
            ],
            "probabilities": list(
                uncertainty.probabilities
            ),
            "top_probability": (
                uncertainty.top_probability
            ),
            "margin": uncertainty.margin,
            "normalized_entropy": (
                uncertainty.normalized_entropy
            ),
            "raw_response": uncertainty.raw_response,
        },
        "action_values": [
            {
                "action": action_value.action,
                "score": action_value.score,
                "probability": (
                    action_value.probability
                ),
            }
            for action_value in step.action_values
        ],
        "selected_action": step.selected_action,
        "terminal": (
            step.terminal_correctness is not None
        ),
        "terminal_correctness": (
            step.terminal_correctness
        ),
    }

def write_rollouts_jsonl(
        rollouts: Iterable[CollectedRollout],
        output_path: Path,
        append: bool = False,
) -> int:
    """
    Write and flush one JSON object per completed rollout.
    """
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    mode = "a" if append else "w"
    count = 0

    with output_path.open(mode, encoding="utf-8",) as output_file:
        for rollout in rollouts:
            record = rollout_to_record(rollout)
            output_file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
            )
            output_file.write("\n")
            output_file.flush()
            count += 1

    return count
