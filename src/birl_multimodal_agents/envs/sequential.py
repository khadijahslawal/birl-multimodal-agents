from dataclasses import dataclass

from birl_multimodal_agents.data.schema import (
    EvidenceObservation,
    VStarExample,
)
from birl_multimodal_agents.envs.runtime import (
    EvidenceItem,
    VStarEvidenceRuntime,
)
from birl_multimodal_agents.trajectories.schema import (
    ANSWER_ACTION_CODES,
    INSPECT_ACTION,
    ActionCode,
    available_action_codes,
)


@dataclass(frozen=True)
class SequentialState:
    """
    Model-facing state at one evidence level.
    """
    example: VStarExample
    observation: EvidenceObservation
    available_actions: tuple[ActionCode, ...]

    def __post_init__(self) -> None:
        if self.example.sample_id != self.observation.sample_id:
            raise ValueError("example and observation sample IDs must match")

        expected_actions = available_action_codes(
            evidence_level=self.observation.level,
            number_of_choices=len(self.example.options),
        )
        if self.available_actions != expected_actions:
            raise ValueError(
                "available_actions is inconsistent with the observation"
            )

    @property
    def sample_id(self) -> str:
        return self.example.sample_id

    @property
    def evidence_level(self) -> int:
        return self.observation.level


@dataclass(frozen=True)
class StepResult:
    """
    Result of applying one legal action to a sequential state.
    """

    state: SequentialState
    action: ActionCode
    next_state: SequentialState | None
    answer_index: int | None
    terminal_correctness: bool | None

    def __post_init__(self) -> None:
        if self.action not in self.state.available_actions:
            raise ValueError("action must be available in the state")

        if self.action == INSPECT_ACTION:
            self._validate_inspect_result()
        else:
            self._validate_answer_result()

    def _validate_inspect_result(self) -> None:
        if self.next_state is None:
            raise ValueError("INSPECT must produce a next state")

        if self.answer_index is not None:
            raise ValueError("INSPECT cannot produce an answer index")

        if self.terminal_correctness is not None:
            raise ValueError("INSPECT cannot have terminal correctness")

        if self.next_state.sample_id != self.state.sample_id:
            raise ValueError("INSPECT cannot change the episode sample")

        if self.next_state.evidence_level != self.state.evidence_level + 1:
            raise ValueError("INSPECT must advance exactly one evidence level")

    def _validate_answer_result(self) -> None:
        if self.next_state is not None:
            raise ValueError("answer actions cannot produce a next state")

        if self.answer_index is None:
            raise ValueError("answer actions must produce an answer index")

        expected_answer_index = ANSWER_ACTION_CODES.index(self.action)

        if self.answer_index != expected_answer_index:
            raise ValueError("answer_index is inconsistent with the action")

        if not isinstance(self.terminal_correctness, bool):
            raise ValueError("answer actions must have terminal correctness")

    @property
    def terminated(self) -> bool:
        return self.next_state is None


class SequentialEvidenceEnvironment:
    """
    Deterministic INSPECT-versus-ANSWER environment.
    """

    def __init__(self, runtime: VStarEvidenceRuntime) -> None:
        self.runtime = runtime

    def reset(self, sample_id: str) -> SequentialState:
        """
        Begin an episode at evidence level 0.
        """
        return self._make_state(
            sample_id=sample_id,
            evidence_level=0,
        )

    def step(
        self,
        state: SequentialState,
        action: ActionCode,
    ) -> StepResult:
        """
        Apply one legal action without mutating the input state.
        """
        if action not in state.available_actions:
            raise ValueError(
                f"Action {action!r} is unavailable at evidence "
                f"Level {state.evidence_level}"
            )

        if action == INSPECT_ACTION:
            next_state = self._make_state(
                sample_id=state.sample_id,
                evidence_level=state.evidence_level + 1,
            )
            return StepResult(
                state=state,
                action=action,
                next_state=next_state,
                answer_index=None,
                terminal_correctness=None,
            )

        answer_index = ANSWER_ACTION_CODES.index(action)
        terminal_correctness = answer_index == state.example.answer_index

        return StepResult(
            state=state,
            action=action,
            next_state=None,
            answer_index=answer_index,
            terminal_correctness=terminal_correctness,
        )

    def _make_state(
        self,
        sample_id: str,
        evidence_level: int,
    ) -> SequentialState:
        item = self.runtime.make_item(
            sample_id=sample_id,
            level=evidence_level,
        )

        return self._state_from_item(item)

    @staticmethod
    def _state_from_item(item: EvidenceItem) -> SequentialState:
        return SequentialState(
            example=item.example,
            observation=item.observation,
            available_actions=available_action_codes(
                evidence_level=item.observation.level,
                number_of_choices=len(item.example.options),
            ),
        )


        
