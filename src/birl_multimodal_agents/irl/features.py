import math 
from dataclasses import dataclass

@dataclass(frozen=True)
class RewardFeatures:
    """
    Features associated with one state-action transition.

    Inspection cost is represented as a negative feature so that a positive inspection-cost weight penalizes INSPECT.
    """

    information_gain: float
    inspection_cost: float 
    answer_utility: float 

    def __post_init__(self) -> None:
        values = self.as_tuple()

        if any(not math.isfinite(value) for value in values):
            raise ValueError(
                "reward features must contain only finite values"
            )

    def as_tuple(self) -> tuple[float, float, float]:
        return (
            float(self.information_gain),
            float(self.inspection_cost),
            float(self.answer_utility),
        )


@dataclass(frozen=True)
class RewardWeights:
    """
    Weights for information gain, inspection cost and answer utility
    """

    information_gain: float 
    inspection_cost: float 
    answer_utility: float 

    def __post_init__(self) -> None:
        values = self.as_tuple()

        if any(not math.isfinite(value) for value in values):
            raise ValueError(
                "reward weights must contain only finite values"
            )


    def as_tuple(self) -> tuple[float, float, float]:
        return (
            float(self.information_gain),
            float(self.inspection_cost),
            float(self.answer_utility),
        )


def inspection_features(
        current_entropy: float,
        next_entropy: float,
) -> RewardFeatures:
    """
    Construct the features for an INSPECT transition.

    Information gain is the reduction in normalized answer entropy.
    It can be negative when the additional evidence increases uncertainity.
    """
    _validate_normalized_value(
        current_entropy,
        name = "current_entropy",
    )
    _validate_normalized_value(
        next_entropy,
        name="next_entropy",
    )

    return RewardFeatures(
        information_gain=current_entropy - next_entropy,
        inspection_cost=-1.0,
        answer_utility=0.0,
    )


def answer_features(correctness_probability: float,) -> RewardFeatures:
    """
    Construct features for an answer action.

    The answer utility is the model's estimated probability that the selected answer is correct rather than the oracle correctness.
    """
    _validate_normalized_value(
        correctness_probability,
        name="correctness_probability",
    )


    return RewardFeatures(
        information_gain=0.0,
        inspection_cost=0.0,
        answer_utility=correctness_probability
    )


def linear_reward(
        weights: RewardWeights,
        features: RewardFeatures,
) -> float:
    """
    Evaluate the linear reward for one feature vector.
    """
    return sum(
        weight * feature
        for weight, feature in zip(
            weights.as_tuple(),
            features.as_tuple(),
            strict=True,
        )
    )



def _validate_normalized_value(
    value: float,
    name: str,
) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")

    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"{name} must be between zero and one"
        )