import math
from collections.abc import Sequence

from birl_multimodal_agents.models.base import ModelPrediction
from birl_multimodal_agents.models.prompting import choice_label
from birl_multimodal_agents.trajectories.schema import (
    ActionCode,
    ActionValue,
    AnswerUncertainty,
)


def probabilities_from_log_scores(log_scores: Sequence[float]) -> tuple[float, ...]:
    """
    Normalizes finite log scores using stable softmax.
    """
    scores = tuple(float(score) for score in log_scores)

    if not scores:
        raise ValueError("log_scores cannot be empty")

    if any(not math.isfinite(score) for score in scores):
        raise ValueError("log_scores must contain only finite values")

    maximum_score = max(scores)
    exponentials = tuple(math.exp(score - maximum_score) for score in scores)
    total = sum(exponentials)

    return tuple(
        exponential / total
        for exponential in exponentials
    )


def choice_probabilities_from_log_scores(log_scores: Sequence[float],) -> tuple[float, ...]:
    """
    Normalize answer-choice scores.

    This compatibility wrapper preserves the existing forced-answer API.
    """
    return probabilities_from_log_scores(log_scores)


def normalized_entropy(probabilities: Sequence[float], ) -> float:
    """
    Return entropy normalized to the interval from zero to one.
    """
    values = _validated_probabilities(probabilities)

    if len(values) <= 1:
        return 0.0

    entropy = -sum(
        probability * math.log(probability)
        for probability in values
        if probability > 0.0
    )
    return entropy / math.log(len(values))



def prediction_margin(probabilities: Sequence[float], ) -> float:
    """
    Return the difference between the two largest probabilities
    """
    values = _validated_probabilities(probabilities)
    ordered = sorted(values, reverse=True)

    if len(ordered) == 1:
        return ordered[0]

    return ordered[0] - ordered[1]

def prediction_from_choice_log_scores(log_scores: Sequence[float], ) -> ModelPrediction:
    probabilities = choice_probabilities_from_log_scores(log_scores)

    predicted_index = max(
        range(len(probabilities)),
        key=probabilities.__getitem__,
    )

    return ModelPrediction(
        predicted_index=predicted_index,
        probabilities=probabilities,
        raw_response=choice_label(predicted_index),
    )

def answer_uncertainty_from_prediction( prediction: ModelPrediction, ) -> AnswerUncertainty:
    """
    Convert a forced-answer prediction into trajectory features.
    """
    probabilities = prediction.probabilities

    return AnswerUncertainty(
        predicted_index=prediction.predicted_index,
        probabilities=probabilities,
        top_probability=max(probabilities),
        margin=prediction_margin(probabilities),
        normalized_entropy=normalized_entropy(probabilities),
        raw_response=prediction.raw_response,
    )


def action_values_from_log_scores(
        actions: Sequence[ActionCode],
        log_scores: Sequence[float],
) -> tuple[ActionValue, ...]:
    """
    Align the action codes with their scores and probabilities
    """
    action_codes = tuple(actions)
    scores = tuple(float(score) for score in log_scores)

    if not action_codes:
        raise ValueError("actions cannot be empty")

    if len(set(action_codes)) != len(action_codes):
        raise ValueError("actions cannot contain duplicates")

    if len(action_codes) != len(scores):
        raise ValueError(
            "actions and log_scores must have the same length"
        )

    probabilities = probabilities_from_log_scores(scores)

    return tuple(
        ActionValue(
            action=action,
            score=score,
            probability=probability,
        )
        for action, score, probability in zip(action_codes, scores, probabilities, strict=True)
    )

def _validated_probabilities(
    probabilities: Sequence[float],
) -> tuple[float, ...]:
    values = tuple(float(probability) for probability in probabilities)

    if not values:
        raise ValueError("probabilities cannot be empty")

    if any(not math.isfinite(probability) for probability in values):
        raise ValueError(
            "probabilities must contain only finite values"
        )

    if any(probability < 0.0 for probability in values):
        raise ValueError("probabilities cannot be negative")

    if not math.isclose(
        sum(values),
        1.0,
        abs_tol=1e-9,
    ):
        raise ValueError("probabilities must sum to one")

    return values