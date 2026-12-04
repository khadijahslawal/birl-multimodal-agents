import math
import random
from dataclasses import dataclass
from typing import Protocol

from birl_multimodal_agents.data.schema import EvidenceObservation, VStarExample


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


class EvidenceBaseline(Protocol):
    name: str
    is_oracle: bool

    def predict(
        self,
        example: VStarExample,
        observation: EvidenceObservation,
    ) -> ModelPrediction: ...


class DeterministicRandomBaseline:
    """A reproducible chance baseline with symmetric random probabilities."""

    name = "random"
    is_oracle = False

    def __init__(self, seed: int) -> None:
        self.seed = seed

    def predict(
        self,
        example: VStarExample,
        observation: EvidenceObservation,
    ) -> ModelPrediction:
        random_generator = random.Random(
            f"{self.seed}:{example.sample_id}:{observation.level}"
        )
        weights = [random_generator.random() + 1e-12 for _ in example.options]
        total_weight = sum(weights)
        probabilities = tuple(weight / total_weight for weight in weights)
        predicted_index = max(
            range(len(probabilities)),
            key=probabilities.__getitem__,
        )
        return ModelPrediction(
            predicted_index=predicted_index,
            probabilities=probabilities,
            raw_response=chr(ord("A") + predicted_index),
        )


class OracleSmokeTestBaseline:
    """Answer-key backend used only to validate runner and scoring plumbing."""

    name = "oracle"
    is_oracle = True

    def predict(
        self,
        example: VStarExample,
        observation: EvidenceObservation,
    ) -> ModelPrediction:
        probabilities = tuple(
            1.0 if index == example.answer_index else 0.0
            for index in range(len(example.options))
        )
        return ModelPrediction(
            predicted_index=example.answer_index,
            probabilities=probabilities,
            raw_response=chr(ord("A") + example.answer_index),
        )


def make_baseline(name: str, seed: int) -> EvidenceBaseline:
    if name == "random":
        return DeterministicRandomBaseline(seed=seed)
    if name == "oracle":
        return OracleSmokeTestBaseline()
    raise ValueError(f"Unknown baseline backend: {name!r}")
