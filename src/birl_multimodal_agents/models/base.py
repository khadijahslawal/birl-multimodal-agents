import math
from dataclasses import dataclass
from typing import Protocol

from birl_multimodal_agents.data.schema import (EvidenceObservation, VStarExample)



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


class EvidenceModel(Protocol):
    name: str
    is_oracle: bool

    def predict(
        self,
        example: VStarExample,
        observation: EvidenceObservation,
    ) -> ModelPrediction: ...