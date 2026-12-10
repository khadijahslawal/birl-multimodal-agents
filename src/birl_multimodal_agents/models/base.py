import math
from dataclasses import dataclass
from typing import Protocol

from birl_multimodal_agents.data.schema import (EvidenceObservation, VStarExample)
from birl_multimodal_agents.trajectories.schema import (ActionCode, ActionValue)


@dataclass(frozen=True)
class ModelPrediction:
    predicted_index: int
    probabilities: tuple[float, ...]
    raw_response: str

    def __post_init__(self) -> None:
        if not self.probabilities:
            raise ValueError("probabilities cannot be empty")
        if not 0 <= self.predicted_index < len(self.probabilities):
            raise ValueError("predicted_index is outside the probability vector")
        if any(probability < 0.0 for probability in self.probabilities):
            raise ValueError("probabilities cannot be negative")
        if not math.isclose(sum(self.probabilities), 1.0, abs_tol=1e-9):
            raise ValueError("probabilities must sum to one")

@dataclass(frozen=True)
class ActionPrediction:
    """
    Policy prediction over the actions legal in one state.
    """

    action_values: tuple[ActionValue,...]
    selected_action: ActionCode #Inspect or answer

    def __post_init__(self) -> None:
        if not self.action_values:
            raise ValueError("action_values cannot be empty")

        actions = tuple(
            action_value.action
            for action_value in self.action_values
        )

        if len(set(actions)) != len(actions):
            raise ValueError(
                "action_values cannot contain duplicate actions"
            )

        if not math.isclose(
            sum(
                action_value.probability
                for action_value in self.action_values
            ),
            1.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "action probabilities must sum to one"
            )

        if self.selected_action not in actions:
            raise ValueError(
                "selected_action must be present in action_values"
            )

        selected_probability = next(
            action_value.probability
            for action_value in self.action_values
            if action_value.action == self.selected_action
        )

        maximum_probability = max(
            action_value.probability
            for action_value in self.action_values
        )

        if not math.isclose(
            selected_probability,
            maximum_probability,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "selected_action must have a maximum probability"
            )


class EvidenceModel(Protocol):
    name: str
    is_oracle: bool

    def predict(
        self,
        example: VStarExample,
        observation: EvidenceObservation,
    ) -> ModelPrediction: ...


class SequentialPolicyModel(Protocol):
    name: str

    def predict_action(
        self,
        example: VStarExample,
        observation: EvidenceObservation,
        available_actions: tuple[ActionCode, ...],
    ) -> ActionPrediction: ...