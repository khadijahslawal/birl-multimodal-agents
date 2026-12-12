import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from birl_multimodal_agents.irl.schema import (
    EvidenceState,
    InferenceEpisode,
    LoggedActionDistribution,
    LoggedPolicyDemonstration,
    TrajectoryDemonstration,
)
from birl_multimodal_agents.trajectories.schema import (
    ANSWER_ACTION_CODES,
)


@dataclass(frozen=True)
class ForcedEvidenceRecord:
    """
    One complete three-level episode and its dataset metadata.
    """

    episode: InferenceEpisode
    options: tuple[str, ...]
    answer_index: int

    def __post_init__(self) -> None:
        options = tuple(self.options)
        object.__setattr__(self, "options", options)

        if len(options) != self.episode.number_of_choices:
            raise ValueError(
                "option count must match the inference episode"
            )

        if any(
            not isinstance(option, str)
            or not option.strip()
            for option in options
        ):
            raise ValueError(
                "options must contain nonempty strings"
            )

        if (
            not isinstance(self.answer_index, int)
            or isinstance(self.answer_index, bool)
            or not 0
            <= self.answer_index
            < len(options)
        ):
            raise ValueError(
                "answer_index is outside the option range"
            )

    @property
    def sample_id(self) -> str:
        return self.episode.sample_id


def load_forced_evidence_records(
    predictions_path: Path,
) -> tuple[ForcedEvidenceRecord, ...]:
    """
    Load forced predictions and group them into complete episodes.
    """
    grouped: dict[str, dict[str, Any]] = {}

    for line_number, raw_record in _read_jsonl(
        predictions_path
    ):
        context = f"{predictions_path}:{line_number}"
        parsed = _parse_forced_prediction(
            raw_record,
            context=context,
        )

        sample_id = parsed["sample_id"]
        existing = grouped.get(sample_id)

        if existing is None:
            existing = {
                "category": parsed["category"],
                "options": parsed["options"],
                "answer_index": parsed["answer_index"],
                "states": {},
            }
            grouped[sample_id] = existing
        else:
            _validate_matching_metadata(
                existing=existing,
                parsed=parsed,
                context=context,
            )

        level = parsed["state"].evidence_level
        states = existing["states"]

        if level in states:
            raise ValueError(
                f"{context}: duplicate evidence level "
                f"{level} for {sample_id!r}"
            )

        states[level] = parsed["state"]

    if not grouped:
        raise ValueError(
            "forced-evidence predictions cannot be empty"
        )

    records: list[ForcedEvidenceRecord] = []

    for sample_id, grouped_record in grouped.items():
        states = grouped_record["states"]
        recorded_levels = set(states)

        if recorded_levels != {0, 1, 2}:
            missing_levels = sorted(
                {0, 1, 2} - recorded_levels
            )
            raise ValueError(
                f"{sample_id!r} is missing evidence "
                f"levels {missing_levels}"
            )

        episode = InferenceEpisode(
            sample_id=sample_id,
            category=grouped_record["category"],
            states=tuple(
                states[level]
                for level in range(3)
            ),
        )
        records.append(
            ForcedEvidenceRecord(
                episode=episode,
                options=grouped_record["options"],
                answer_index=(
                    grouped_record["answer_index"]
                ),
            )
        )

    return tuple(records)


@dataclass(frozen=True)
class ObservedInferenceRecord:
    """
    One real episode paired with its observed VLM trajectory.
    """

    forced_evidence: ForcedEvidenceRecord
    demonstration: TrajectoryDemonstration
    policy_demonstration: LoggedPolicyDemonstration
    terminal_correctness: bool

    def __post_init__(self) -> None:
        self.demonstration.validate_for(
            self.forced_evidence.episode
        )
        self.policy_demonstration.validate_for(
            self.forced_evidence.episode
        )

        if (
            self.policy_demonstration.sample_id
            != self.demonstration.sample_id
        ):
            raise ValueError(
                "hard and logged-policy demonstrations must "
                "have the same sample ID"
            )

        if len(self.policy_demonstration.steps) != len(
            self.demonstration.actions
        ):
            raise ValueError(
                "hard and logged-policy demonstrations must "
                "contain the same visited states"
            )

        if not isinstance(
            self.terminal_correctness,
            bool,
        ):
            raise ValueError(
                "terminal_correctness must be boolean"
            )

        selected_answer_index = (
            ANSWER_ACTION_CODES.index(
                self.demonstration.terminal_action
            )
        )
        expected_correctness = (
            selected_answer_index
            == self.forced_evidence.answer_index
        )

        if (
            self.terminal_correctness
            != expected_correctness
        ):
            raise ValueError(
                "terminal correctness is inconsistent "
                "with the selected and reference answers"
            )

    @property
    def episode(self) -> InferenceEpisode:
        return self.forced_evidence.episode

    @property
    def sample_id(self) -> str:
        return self.episode.sample_id

    @property
    def pair(
        self,
    ) -> tuple[
        InferenceEpisode,
        TrajectoryDemonstration,
    ]:
        return (
            self.episode,
            self.demonstration,
        )

    @property
    def policy_pair(
        self,
    ) -> tuple[
        InferenceEpisode,
        LoggedPolicyDemonstration,
    ]:
        return (
            self.episode,
            self.policy_demonstration,
        )


def load_observed_inference_records(
    predictions_path: Path,
    rollouts_path: Path,
    forced_probability_tolerance: float = 1e-9,
) -> tuple[ObservedInferenceRecord, ...]:
    """
    Join forced evidence at all three levels to greedy trajectories.

    Each rollout re-computes the forced-answer probabilities; they must match
    the forced-evidence file within ``forced_probability_tolerance``
    (absolute). The default is strict. Runs collected on different hardware or
    library versions differ by bf16 noise, so cross-run analyses can pass a
    looser tolerance. The reward features always come from the
    forced-evidence file.
    """
    if (
        not math.isfinite(forced_probability_tolerance)
        or forced_probability_tolerance < 0.0
    ):
        raise ValueError(
            "forced_probability_tolerance must be finite and non-negative"
        )
    forced_records = load_forced_evidence_records(
        predictions_path
    )
    forced_by_id = {
        record.sample_id: record
        for record in forced_records
    }

    observed_records: list[
        ObservedInferenceRecord
    ] = []
    seen_sample_ids: set[str] = set()

    for line_number, raw_record in _read_jsonl(
        rollouts_path
    ):
        context = f"{rollouts_path}:{line_number}"
        sample_id = raw_record.get("sample_id")

        if (
            not isinstance(sample_id, str)
            or not sample_id.strip()
        ):
            raise ValueError(
                f"{context}: sample_id must be a "
                "nonempty string"
            )

        if sample_id in seen_sample_ids:
            raise ValueError(
                f"{context}: duplicate rollout for "
                f"{sample_id!r}"
            )

        if sample_id not in forced_by_id:
            raise ValueError(
                f"{context}: rollout sample "
                f"{sample_id!r} has no forced-evidence data"
            )

        observed_records.append(
            _parse_rollout_record(
                record=raw_record,
                forced=forced_by_id[sample_id],
                context=context,
                forced_probability_tolerance=(
                    forced_probability_tolerance
                ),
            )
        )
        seen_sample_ids.add(sample_id)

    missing_rollouts = (
        set(forced_by_id) - seen_sample_ids
    )
    if missing_rollouts:
        preview = sorted(missing_rollouts)[:5]
        raise ValueError(
            "forced-evidence samples are missing rollouts: "
            f"{preview}"
        )

    return tuple(observed_records)


def _parse_rollout_record(
    record: dict[str, Any],
    forced: ForcedEvidenceRecord,
    context: str,
    forced_probability_tolerance: float = 1e-9,
) -> ObservedInferenceRecord:
    try:
        schema_version = record["schema_version"]
        sample_id = record["sample_id"]
        category = record["category"]
        options = record["options"]
        answer_index = record["answer"]["index"]
        trajectory = record["trajectory"]
        steps = trajectory["steps"]
        inspection_count = trajectory[
            "inspection_count"
        ]
        terminal_level = trajectory[
            "terminal_evidence_level"
        ]
        selected_answer = trajectory[
            "selected_answer"
        ]["label"]
        terminal_correctness = trajectory["correct"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"{context}: missing or invalid rollout field"
        ) from error

    if schema_version != "sequential-rollout-v1":
        raise ValueError(
            f"{context}: unsupported rollout schema "
            f"{schema_version!r}"
        )

    if sample_id != forced.sample_id:
        raise ValueError(
            f"{context}: rollout and forced-evidence "
            "sample IDs do not match"
        )

    if category != forced.episode.category:
        raise ValueError(
            f"{context}: rollout category does not match "
            "forced-evidence category"
        )

    if tuple(options) != forced.options:
        raise ValueError(
            f"{context}: rollout options do not match "
            "forced-evidence options"
        )

    if answer_index != forced.answer_index:
        raise ValueError(
            f"{context}: rollout answer index does not match "
            "forced-evidence answer index"
        )

    if not isinstance(steps, list) or not steps:
        raise ValueError(
            f"{context}: trajectory steps must be "
            "a nonempty list"
        )

    if len(steps) > 3:
        raise ValueError(
            f"{context}: trajectory cannot contain "
            "more than three steps"
        )

    actions: list[str] = []
    logged_policy_steps: list[
        LoggedActionDistribution
    ] = []

    for expected_level, step in enumerate(steps):
        try:
            timestep = step["timestep"]
            state_record = step["state"]
            state_sample_id = state_record["sample_id"]
            state_category = state_record["category"]
            evidence_level = state_record[
                "evidence_level"
            ]
            number_of_choices = state_record[
                "number_of_choices"
            ]
            inspections_taken = state_record[
                "inspections_taken"
            ]
            available_actions = state_record[
                "available_actions"
            ]
            probabilities = step[
                "answer_uncertainty"
            ]["probabilities"]
            action_values = step["action_values"]
            selected_action = step["selected_action"]
        except (KeyError, TypeError) as error:
            raise ValueError(
                f"{context}: invalid trajectory step "
                f"{expected_level}"
            ) from error

        if timestep != expected_level:
            raise ValueError(
                f"{context}: trajectory timesteps "
                "must be sequential"
            )

        if evidence_level != expected_level:
            raise ValueError(
                f"{context}: trajectory evidence levels "
                "must be sequential"
            )

        if inspections_taken != expected_level:
            raise ValueError(
                f"{context}: inspections_taken is "
                "inconsistent with the timestep"
            )

        if state_sample_id != sample_id:
            raise ValueError(
                f"{context}: trajectory step sample ID "
                "does not match the rollout"
            )

        if state_category != category:
            raise ValueError(
                f"{context}: trajectory step category "
                "does not match the rollout"
            )

        forced_state = forced.episode.state_at(
            expected_level
        )

        if (
            number_of_choices
            != forced_state.number_of_choices
        ):
            raise ValueError(
                f"{context}: trajectory choice count "
                "does not match forced evidence"
            )

        if tuple(available_actions) != (
            forced_state.available_actions
        ):
            raise ValueError(
                f"{context}: trajectory available actions "
                "do not match the inference state"
            )

        try:
            logged_probabilities = tuple(
                float(probability)
                for probability in probabilities
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{context}: trajectory probabilities "
                "must be numeric"
            ) from error

        expected_probabilities = (
            forced_state.answer_probabilities
        )
        if (
            len(logged_probabilities)
            != len(expected_probabilities)
            or any(
                not math.isclose(
                    logged,
                    expected,
                    rel_tol=0.0,
                    abs_tol=forced_probability_tolerance,
                )
                for logged, expected in zip(
                    logged_probabilities,
                    expected_probabilities,
                    strict=True,
                )
            )
        ):
            raise ValueError(
                f"{context}: trajectory answer "
                "probabilities do not match forced evidence"
            )

        if not isinstance(action_values, list):
            raise ValueError(
                f"{context}: action_values must be a list"
            )

        try:
            logged_actions = tuple(
                action_value["action"]
                for action_value in action_values
            )
            logged_action_probabilities = tuple(
                float(action_value["probability"])
                for action_value in action_values
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"{context}: invalid logged action values"
            ) from error

        logged_policy_step = LoggedActionDistribution(
            evidence_level=expected_level,
            actions=logged_actions,
            probabilities=logged_action_probabilities,
        )

        if logged_policy_step.actions != (
            forced_state.available_actions
        ):
            raise ValueError(
                f"{context}: logged policy actions do not "
                "match the inference state"
            )

        actions.append(selected_action)
        logged_policy_steps.append(logged_policy_step)

    demonstration = TrajectoryDemonstration(
        sample_id=sample_id,
        actions=tuple(actions),
    )
    demonstration.validate_for(
        forced.episode
    )
    policy_demonstration = LoggedPolicyDemonstration(
        sample_id=sample_id,
        steps=tuple(logged_policy_steps),
    )
    policy_demonstration.validate_for(
        forced.episode
    )

    if (
        not isinstance(inspection_count, int)
        or isinstance(inspection_count, bool)
        or inspection_count
        != demonstration.inspection_count
    ):
        raise ValueError(
            f"{context}: recorded inspection count "
            "is inconsistent with the actions"
        )

    if (
        not isinstance(terminal_level, int)
        or isinstance(terminal_level, bool)
        or terminal_level
        != demonstration.terminal_evidence_level
    ):
        raise ValueError(
            f"{context}: recorded terminal level "
            "is inconsistent with the actions"
        )

    if (
        selected_answer
        != demonstration.terminal_action
    ):
        raise ValueError(
            f"{context}: selected answer is inconsistent "
            "with the terminal action"
        )

    if not isinstance(terminal_correctness, bool):
        raise ValueError(
            f"{context}: terminal correctness "
            "must be boolean"
        )

    final_index = len(steps) - 1

    for index, step in enumerate(steps):
        expected_terminal = index == final_index
        recorded_terminal = step.get("terminal")
        step_correctness = step.get(
            "terminal_correctness"
        )

        if (
            not isinstance(recorded_terminal, bool)
            or recorded_terminal != expected_terminal
        ):
            raise ValueError(
                f"{context}: trajectory terminal flags "
                "are inconsistent"
            )

        if expected_terminal:
            if (
                not isinstance(step_correctness, bool)
                or step_correctness
                != terminal_correctness
            ):
                raise ValueError(
                    f"{context}: terminal step correctness "
                    "is inconsistent"
                )
        elif step_correctness is not None:
            raise ValueError(
                f"{context}: nonterminal step cannot "
                "have terminal correctness"
            )

    return ObservedInferenceRecord(
        forced_evidence=forced,
        demonstration=demonstration,
        policy_demonstration=policy_demonstration,
        terminal_correctness=terminal_correctness,
    )



def _parse_forced_prediction(
    record: dict[str, Any],
    context: str,
) -> dict[str, Any]:
    try:
        sample_id = record["sample_id"]
        category = record["category"]
        options = record["options"]
        answer_index = record["answer"]["index"]
        evidence_level = record["evidence"]["level"]
        prediction = record["prediction"]
        probabilities = prediction["probabilities"]
        recorded_entropy = prediction[
            "normalized_entropy"
        ]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"{context}: missing or invalid "
            "forced-evidence field"
        ) from error

    if (
        not isinstance(sample_id, str)
        or not sample_id.strip()
    ):
        raise ValueError(
            f"{context}: sample_id must be a "
            "nonempty string"
        )

    if (
        not isinstance(category, str)
        or not category.strip()
    ):
        raise ValueError(
            f"{context}: category must be a "
            "nonempty string"
        )

    if (
        not isinstance(options, list)
        or any(
            not isinstance(option, str)
            or not option.strip()
            for option in options
        )
    ):
        raise ValueError(
            f"{context}: options must be a list "
            "of nonempty strings"
        )

    if (
        not isinstance(answer_index, int)
        or isinstance(answer_index, bool)
    ):
        raise ValueError(
            f"{context}: answer index must be an integer"
        )

    if (
        not isinstance(evidence_level, int)
        or isinstance(evidence_level, bool)
    ):
        raise ValueError(
            f"{context}: evidence level must be an integer"
        )

    if not isinstance(probabilities, list):
        raise ValueError(
            f"{context}: probabilities must be a list"
        )

    state = EvidenceState(
        evidence_level=evidence_level,
        answer_probabilities=tuple(probabilities),
    )

    try:
        entropy = float(recorded_entropy)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{context}: normalized entropy must be numeric"
        ) from error

    if not math.isclose(
        entropy,
        state.normalized_entropy,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(
            f"{context}: recorded normalized entropy "
            "does not match the probabilities"
        )

    return {
        "sample_id": sample_id,
        "category": category,
        "options": tuple(options),
        "answer_index": answer_index,
        "state": state,
    }


def _validate_matching_metadata(
    existing: dict[str, Any],
    parsed: dict[str, Any],
    context: str,
) -> None:
    for field in (
        "category",
        "options",
        "answer_index",
    ):
        if existing[field] != parsed[field]:
            raise ValueError(
                f"{context}: inconsistent {field} "
                "across evidence levels"
            )


def _read_jsonl(
    path: Path,
) -> tuple[tuple[int, dict[str, Any]], ...]:
    records: list[tuple[int, dict[str, Any]]] = []

    with path.open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(
            input_file,
            start=1,
        ):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON"
                ) from error

            if not isinstance(record, dict):
                raise ValueError(
                    f"{path}:{line_number}: JSONL record "
                    "must be an object"
                )

            records.append((line_number, record))

    return tuple(records)
