import random
from collections.abc import Iterable

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.likelihood import (
    DemonstrationPair,
)
from birl_multimodal_agents.irl.planning import (
    PlannedEpisode,
    PlannedLevel,
    plan_episode,
)
from birl_multimodal_agents.irl.schema import (
    InferenceEpisode,
    TrajectoryDemonstration,
)
from birl_multimodal_agents.trajectories.schema import (
    INSPECT_ACTION,
    ActionCode,
)


def sample_demonstration(
    episode: InferenceEpisode,
    weights: RewardWeights,
    rng: random.Random,
    inverse_temperature: float = 1.0,
) -> TrajectoryDemonstration:
    """
    Sample one complete trajectory from a Boltzmann policy.
    """
    plan = plan_episode(
        episode=episode,
        weights=weights,
        inverse_temperature=inverse_temperature,
    )

    return _sample_from_plan(
        episode=episode,
        plan=plan,
        rng=rng,
    )


def sample_demonstration_dataset(
    episodes: Iterable[InferenceEpisode],
    weights: RewardWeights,
    rollouts_per_episode: int = 1,
    seed: int = 42,
    inverse_temperature: float = 1.0,
) -> tuple[DemonstrationPair, ...]:
    """
    Sample repeated trajectories for each synthetic episode.
    """
    inference_episodes = tuple(episodes)

    if not inference_episodes:
        raise ValueError(
            "synthetic episodes cannot be empty"
        )

    if (
        not isinstance(rollouts_per_episode, int)
        or isinstance(rollouts_per_episode, bool)
        or rollouts_per_episode <= 0
    ):
        raise ValueError(
            "rollouts_per_episode must be a positive integer"
        )

    rng = random.Random(seed)
    pairs: list[DemonstrationPair] = []

    for episode in inference_episodes:
        plan = plan_episode(
            episode=episode,
            weights=weights,
            inverse_temperature=inverse_temperature,
        )

        for _ in range(rollouts_per_episode):
            demonstration = _sample_from_plan(
                episode=episode,
                plan=plan,
                rng=rng,
            )
            pairs.append(
                (episode, demonstration)
            )

    return tuple(pairs)


def _sample_from_plan(
    episode: InferenceEpisode,
    plan: PlannedEpisode,
    rng: random.Random,
) -> TrajectoryDemonstration:
    actions: list[ActionCode] = []

    for evidence_level in range(3):
        planned_level = plan.level_at(
            evidence_level
        )
        selected_action = _sample_action(
            planned_level=planned_level,
            rng=rng,
        )
        actions.append(selected_action)

        if selected_action != INSPECT_ACTION:
            break

    demonstration = TrajectoryDemonstration(
        sample_id=episode.sample_id,
        actions=tuple(actions),
    )
    demonstration.validate_for(episode)

    return demonstration

def _sample_action(
    planned_level: PlannedLevel,
    rng: random.Random,
) -> ActionCode:
    draw = rng.random()
    cumulative_probability = 0.0

    for action_value in planned_level.action_values:
        cumulative_probability += (
            action_value.probability
        )

        if draw < cumulative_probability:
            return action_value.action

    # Protect against floating-point sums ending just below one.
    return planned_level.action_values[-1].action