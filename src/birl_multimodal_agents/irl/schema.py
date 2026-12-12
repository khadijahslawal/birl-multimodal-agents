import math
from dataclasses import dataclass

from birl_multimodal_agents.trajectories.schema import (
    ALL_ACTION_CODES,
    ANSWER_ACTION_CODES,
    INSPECT_ACTION,
    ActionCode,
    available_action_codes,
)


@dataclass(frozen=True)
class EvidenceState:
    """
    Answer beliefs available at one evidence level.
    """

    evidence_level: int 
    answer_probabilities: tuple[float,...]

    def __post_init__(self) -> None:
        if self.evidence_level not in (0, 1, 2):
            raise ValueError(
                "evidence_level must be 0, 1, or 2"
            )

        probabilities = tuple(
            float(probability)
            for probability in self.answer_probabilities
        )

        object.__setattr__(
            self,
            "answer_probabilities",
            probabilities,
        )

        if not 2 <= len(probabilities) <= 4:
            raise ValueError(
                "answer_probabilities must contain between two and four values"
            )

        if any(not math.isfinite(probability)
               for probability in probabilities):
            raise ValueError(
                "answer probabilities must be finite"
            )

        if any(
            probability < 0.0
            for probability in probabilities
        ):
            raise ValueError(
                "answer probabilities cannot be negative"
            )

        if not math.isclose(
            sum(probabilities),
            1.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "answer probabilities must sum to one"
            )


    @property
    def number_of_choices(self) -> int:
        return len(self.answer_probabilities)

    @property
    def available_actions(self) -> tuple[ActionCode, ...]:
        return available_action_codes(
            evidence_level=self.evidence_level,
            number_of_choices=self.number_of_choices,
        )

    @property
    def normalized_entropy(self) -> float:
        entropy = -sum(
            probability * math.log(probability)
            for probability in self.answer_probabilities
            if probability > 0.0
        )
        return entropy / math.log(self.number_of_choices)

    def probability_for(
        self,
        action: ActionCode,
    ) -> float:
        """
        Return the estimated correctness probability for an answer.
        """
        if action == INSPECT_ACTION:
            raise ValueError(
                "INSPECT does not have an answer probability"
            )

        if action not in ANSWER_ACTION_CODES:
            raise ValueError(
                f"unknown answer action: {action!r}"
            )

        answer_index = ANSWER_ACTION_CODES.index(action)

        if answer_index >= self.number_of_choices:
            raise ValueError(
                f"answer action {action!r} is unavailable "
                f"for {self.number_of_choices} choices"
            )

        return self.answer_probabilities[answer_index]


@dataclass(frozen=True)
class InferenceEpisode:
    """
    The complete three-level belief sequence for one question.
    """

    sample_id: str
    category: str
    states: tuple[EvidenceState, ...]

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty")

        if not self.category.strip():
            raise ValueError("category cannot be empty")

        states = tuple(self.states)
        object.__setattr__(self, "states", states)

        if len(states) != 3:
            raise ValueError(
                "an inference episode must contain "
                "exactly three evidence states"
            )

        recorded_levels = tuple(
            state.evidence_level
            for state in states
        )
        if recorded_levels != (0, 1, 2):
            raise ValueError(
                "inference states must be ordered as levels 0, 1, and 2"
            )

        choice_counts = {
            state.number_of_choices
            for state in states
        }
        if len(choice_counts) != 1:
            raise ValueError(
                "all inference states must have the same "
                "number of answer choices"
            )

    @property
    def number_of_choices(self) -> int:
        return self.states[0].number_of_choices

    def state_at(
        self,
        evidence_level: int,
    ) -> EvidenceState:
        if evidence_level not in (0, 1, 2):
            raise ValueError(
                "evidence_level must be 0, 1, or 2"
            )

        return self.states[evidence_level]


@dataclass(frozen=True)
class TrajectoryDemonstration:
    """
    One observed sequence of INSPECT actions followed by an answer.
    """

    sample_id: str
    actions: tuple[ActionCode, ...]

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty")

        actions = tuple(self.actions)
        object.__setattr__(self, "actions", actions)

        if not actions:
            raise ValueError(
                "demonstration actions cannot be empty"
            )

        if len(actions) > 3:
            raise ValueError(
                "a demonstration cannot contain more than "
                "three actions"
            )

        if any(
            action not in ALL_ACTION_CODES
            for action in actions
        ):
            raise ValueError(
                "demonstration contains an unknown action"
            )

        if any(
            action != INSPECT_ACTION
            for action in actions[:-1]
        ):
            raise ValueError(
                "only INSPECT may precede the terminal answer"
            )

        if actions[-1] not in ANSWER_ACTION_CODES:
            raise ValueError(
                "a demonstration must terminate with an answer"
            )

    @property
    def inspection_count(self) -> int:
        return len(self.actions) - 1

    @property
    def terminal_evidence_level(self) -> int:
        return len(self.actions) - 1

    @property
    def terminal_action(self) -> ActionCode:
        return self.actions[-1]

    def validate_for(
        self,
        episode: InferenceEpisode,
    ) -> None:
        """
        Validate this demonstration against its complete episode.
        """
        if self.sample_id != episode.sample_id:
            raise ValueError(
                "demonstration and episode sample IDs must match"
            )

        for evidence_level, action in enumerate(self.actions):
            state = episode.state_at(evidence_level)

            if action not in state.available_actions:
                raise ValueError(
                    f"action {action!r} is unavailable at "
                    f"evidence level {evidence_level}"
                )


@dataclass(frozen=True)
class LoggedActionDistribution:
    """
    The VLM's logged policy distribution at one visited state.
    """

    evidence_level: int
    actions: tuple[ActionCode, ...]
    probabilities: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.evidence_level not in (0, 1, 2):
            raise ValueError(
                "evidence_level must be 0, 1, or 2"
            )

        actions = tuple(self.actions)
        probabilities = tuple(
            float(probability)
            for probability in self.probabilities
        )
        object.__setattr__(self, "actions", actions)
        object.__setattr__(
            self,
            "probabilities",
            probabilities,
        )

        if not actions:
            raise ValueError("logged actions cannot be empty")

        if len(actions) != len(probabilities):
            raise ValueError(
                "logged actions and probabilities must have "
                "the same length"
            )

        if len(set(actions)) != len(actions):
            raise ValueError(
                "logged actions cannot contain duplicates"
            )

        if any(
            action not in ALL_ACTION_CODES
            for action in actions
        ):
            raise ValueError(
                "logged actions contain an unknown action"
            )

        if any(
            not math.isfinite(probability)
            for probability in probabilities
        ):
            raise ValueError(
                "logged action probabilities must be finite"
            )

        if any(
            probability < 0.0
            for probability in probabilities
        ):
            raise ValueError(
                "logged action probabilities cannot be negative"
            )

        if not math.isclose(
            sum(probabilities),
            1.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "logged action probabilities must sum to one"
            )

    def probability_for(
        self,
        action: ActionCode,
    ) -> float:
        try:
            index = self.actions.index(action)
        except ValueError as error:
            raise ValueError(
                f"action {action!r} is not logged at evidence "
                f"level {self.evidence_level}"
            ) from error

        return self.probabilities[index]


@dataclass(frozen=True)
class LoggedPolicyDemonstration:
    """
    Logged VLM action distributions at every visited state.
    """

    sample_id: str
    steps: tuple[LoggedActionDistribution, ...]

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty")

        steps = tuple(self.steps)
        object.__setattr__(self, "steps", steps)

        if not steps:
            raise ValueError(
                "logged policy demonstration cannot be empty"
            )

        if len(steps) > 3:
            raise ValueError(
                "logged policy demonstration cannot contain "
                "more than three steps"
            )

        recorded_levels = tuple(
            step.evidence_level
            for step in steps
        )
        if recorded_levels != tuple(range(len(steps))):
            raise ValueError(
                "logged policy evidence levels must be sequential"
            )

    def validate_for(
        self,
        episode: InferenceEpisode,
    ) -> None:
        if self.sample_id != episode.sample_id:
            raise ValueError(
                "logged policy and episode sample IDs must match"
            )

        for step in self.steps:
            expected_actions = episode.state_at(
                step.evidence_level
            ).available_actions
            if step.actions != expected_actions:
                raise ValueError(
                    "logged policy actions must match the actions "
                    "available in the inference state"
                )
