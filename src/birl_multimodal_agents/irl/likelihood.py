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
    LoggedPolicyDemonstration,
    TrajectoryDemonstration,
)
from birl_multimodal_agents.trajectories.schema import (
    ActionCode,
)

DemonstrationPair = tuple[
    InferenceEpisode,
    TrajectoryDemonstration,
]
LoggedPolicyPair = tuple[
    InferenceEpisode,
    LoggedPolicyDemonstration,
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


def logged_policy_log_likelihood(
    episode: InferenceEpisode,
    demonstration: LoggedPolicyDemonstration,
    weights: RewardWeights,
    inverse_temperature: float = 1.0,
) -> float:
    """
    Return the logged VLM policy's expected log-likelihood.

    This is the negative cross-entropy between each logged VLM action
    distribution and the reward-induced Boltzmann policy.
    """
    demonstration.validate_for(episode)

    plan = plan_episode(
        episode=episode,
        weights=weights,
        inverse_temperature=inverse_temperature,
    )

    return sum(
        logged_probability
        * _log_action_probability(
            planned_level=plan.level_at(
                step.evidence_level
            ),
            selected_action=action,
            inverse_temperature=inverse_temperature,
        )
        for step in demonstration.steps
        for action, logged_probability in zip(
            step.actions,
            step.probabilities,
            strict=True,
        )
        if logged_probability > 0.0
    )


def logged_policy_dataset_log_likelihood(
    pairs: Iterable[LoggedPolicyPair],
    weights: RewardWeights,
    inverse_temperature: float = 1.0,
) -> float:
    """
    Sum the logged-policy cross-entropy objective over episodes.
    """
    policy_pairs = tuple(pairs)

    if not policy_pairs:
        raise ValueError(
            "logged-policy dataset cannot be empty"
        )

    return sum(
        logged_policy_log_likelihood(
            episode=episode,
            demonstration=demonstration,
            weights=weights,
            inverse_temperature=inverse_temperature,
        )
        for episode, demonstration in policy_pairs
    )


def mean_logged_policy_log_likelihood(
    pairs: Iterable[LoggedPolicyPair],
    weights: RewardWeights,
    inverse_temperature: float = 1.0,
) -> float:
    """
    Normalize the logged-policy objective by visited state count.
    """
    policy_pairs = tuple(pairs)

    if not policy_pairs:
        raise ValueError(
            "logged-policy dataset cannot be empty"
        )

    visited_state_count = sum(
        len(demonstration.steps)
        for _, demonstration in policy_pairs
    )

    return logged_policy_dataset_log_likelihood(
        pairs=policy_pairs,
        weights=weights,
        inverse_temperature=inverse_temperature,
    ) / visited_state_count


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
