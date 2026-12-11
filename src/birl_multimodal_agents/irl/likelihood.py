import math
from collections.abc import Iterable

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.planning import (
    PlannedLevel,
    plan_episode,
)
from birl_multimodal_agents.irl.schema import (
    InferenceEpisode,
    TrajectoryDemonstration,
)
from birl_multimodal_agents.trajectories.schema import (
    ActionCode,
)


DemonstrationPair = tuple[
    InferenceEpisode,
    TrajectoryDemonstration,
]


def demonstration_log_likelihood(
    episode: InferenceEpisode,
    demonstration: TrajectoryDemonstration,
    weights: RewardWeights,
    inverse_temperature: float = 1.0,
) -> float:
    """
    Return the summed action log-likelihood of one trajectory.
    """
    demonstration.validate_for(episode)

    plan = plan_episode(
        episode=episode,
        weights=weights,
        inverse_temperature=inverse_temperature,
    )

    return sum(
        _log_action_probability(
            planned_level=plan.level_at(evidence_level),
            selected_action=selected_action,
            inverse_temperature=inverse_temperature,
        )
        for evidence_level, selected_action in enumerate(
            demonstration.actions
        )
    )


def dataset_log_likelihood(
    pairs: Iterable[DemonstrationPair],
    weights: RewardWeights,
    inverse_temperature: float = 1.0,
) -> float:
    """
    Return the total log-likelihood of a demonstration dataset.

    Repeated episodes are allowed so the function can support multiple
    rollouts for the same question.
    """
    demonstration_pairs = tuple(pairs)

    if not demonstration_pairs:
        raise ValueError(
            "demonstration dataset cannot be empty"
        )

    return sum(
        demonstration_log_likelihood(
            episode=episode,
            demonstration=demonstration,
            weights=weights,
            inverse_temperature=inverse_temperature,
        )
        for episode, demonstration in demonstration_pairs
    )


def mean_action_log_likelihood(
    pairs: Iterable[DemonstrationPair],
    weights: RewardWeights,
    inverse_temperature: float = 1.0,
) -> float:
    """
    Return log-likelihood normalized by the number of decisions.
    """
    demonstration_pairs = tuple(pairs)

    if not demonstration_pairs:
        raise ValueError(
            "demonstration dataset cannot be empty"
        )

    action_count = sum(
        len(demonstration.actions)
        for _, demonstration in demonstration_pairs
    )

    return dataset_log_likelihood(
        pairs=demonstration_pairs,
        weights=weights,
        inverse_temperature=inverse_temperature,
    ) / action_count


def _log_action_probability(
    planned_level: PlannedLevel,
    selected_action: ActionCode,
    inverse_temperature: float,
) -> float:
    """
    Evaluate one action with a numerically stable log-softmax.
    """
    selected_score = planned_level.score_for(
        selected_action
    )

    scaled_scores = tuple(
        inverse_temperature * action_value.score
        for action_value in planned_level.action_values
    )
    maximum_score = max(scaled_scores)

    log_normalizer = (
        maximum_score
        + math.log(
            sum(
                math.exp(score - maximum_score)
                for score in scaled_scores
            )
        )
    )

    return (
        inverse_temperature * selected_score
        - log_normalizer
    )