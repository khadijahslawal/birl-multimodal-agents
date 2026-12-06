import math
from collections.abc import Sequence

from birl_multimodal_agents.models.baselines import ModelPrediction
from birl_multimodal_agents.models.prompting import choice_label

def choice_probabilities_from_log_scores(log_scores: Sequence[float],) -> tuple[float, ...]:
    """
    Normalize the choice log-scores into probabilities using stable softmax.
    """
    scores = tuple(float(score) for score in log_scores)

    if not scores:
        raise ValueError("log_scores cannot be empty")

    if any (not math.isfinite(score) for score in scores):
        raise ValueError("log_scores must contain only finite values")

    maximum_score = max(scores)
    exponentials = tuple(math.exp(score - maximum_score) for score in scores)
    total = sum(exponentials)

    return tuple(
        exponential / total 
        for exponential in exponentials
    )

def prediction_from_choice_log_scores(log_scores: Sequence[float]) -> ModelPrediction:
    probabilities = choice_probabilities_from_log_scores(log_scores)
    # alternative to np.argmax
    # probabilities = [0.15, 0.72, 0.13]
    # print(predicted_index)  # Output: 1
    predicted_index = max(range(len(probabilities)), key=probabilities.__getitem__,)

    return ModelPrediction(
        predicted_index=predicted_index,
        probabilities=probabilities,
        raw_response=choice_label(predicted_index),
    )