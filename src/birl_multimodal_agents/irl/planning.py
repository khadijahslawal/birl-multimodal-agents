import math
from dataclasses import dataclass

from birl_multimodal_agents.irl.features import (
    RewardFeatures,
    RewardWeights,
    answer_features,
    inspection_features,
    linear_reward,
)
from birl_multimodal_agents.irl.schema import (
    InferenceEpisode,
)
from birl_multimodal_agents.models.scoring import (
    probabilities_from_log_scores,
)
from birl_multimodal_agents.trajectories.schema import (
    INSPECT_ACTION,
    ActionCode,
    ActionValue,
)


@dataclass(frozen=True)
class PlannedLevel:
    """
    Boltzmann policy values for every legal action at one level.
    """

    evidence_level: int
    action_values: tuple[ActionValue, ...]

    def __post_init__(self) -> None:
        if self.evidence_level not in (0, 1, 2):
            raise ValueError(
                "evidence_level must be 0, 1, or 2"
            )

        action_values = tuple(self.action_values)
        object.__setattr__(
            self,
            "action_values",
            action_values,
        )

        if not action_values:
            raise ValueError(
                "action_values cannot be empty"
            )

        actions = tuple(
            action_value.action
            for action_value in action_values
        )
        if len(set(actions)) != len(actions):
            raise ValueError(
                "action_values cannot contain duplicate actions"
            )

        if not math.isclose(
            sum(
                action_value.probability
                for action_value in action_values
            ),
            1.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "action probabilities must sum to one"
            )

    @property
    def optimal_value(self) -> float:
        return max(
            action_value.score
            for action_value in self.action_values
        )

    def score_for(
        self,
        action: ActionCode,
    ) -> float:
        return self._value_for(action).score

    def probability_for(
        self,
        action: ActionCode,
    ) -> float:
        return self._value_for(action).probability

    def _value_for(
        self,
        action: ActionCode,
    ) -> ActionValue:
        for action_value in self.action_values:
            if action_value.action == action:
                return action_value

        raise ValueError(
            f"action {action!r} is unavailable at "
            f"evidence level {self.evidence_level}"
        )


@dataclass(frozen=True)
class PlannedEpisode:
    """
    A complete finite-horizon policy for one inference episode.
    """

    sample_id: str
    levels: tuple[PlannedLevel, ...]

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty")

        levels = tuple(self.levels)
        object.__setattr__(self, "levels", levels)

        recorded_levels = tuple(
            level.evidence_level
            for level in levels
        )
        if recorded_levels != (0, 1, 2):
            raise ValueError(
                "planned levels must be ordered as 0, 1, and 2"
            )

    def level_at(
        self,
        evidence_level: int,
    ) -> PlannedLevel:
        if evidence_level not in (0, 1, 2):
            raise ValueError(
                "evidence_level must be 0, 1, or 2"
            )

        return self.levels[evidence_level]


def action_features(
    episode: InferenceEpisode,
    evidence_level: int,
    action: ActionCode,
) -> RewardFeatures:
    """
    Construct the reward features for one legal action.
    """
    state = episode.state_at(evidence_level)

    if action not in state.available_actions:
        raise ValueError(
            f"action {action!r} is unavailable at "
            f"evidence level {evidence_level}"
        )

    if action == INSPECT_ACTION:
        next_state = episode.state_at(
            evidence_level + 1
        )
        return inspection_features(
            current_entropy=state.normalized_entropy,
            next_entropy=next_state.normalized_entropy,
        )

    return answer_features(
        correctness_probability=state.probability_for(
            action
        )
    )


def plan_episode(
    episode: InferenceEpisode,
    weights: RewardWeights,
    inverse_temperature: float = 1.0,
) -> PlannedEpisode:
    """
    Solve the deterministic finite-horizon episode backward.

    Continuation values use a hard Bellman maximum. The resulting
    action values are converted into a Boltzmann policy using the
    supplied inverse temperature.
    """
    _validate_inverse_temperature(
        inverse_temperature
    )

    planned_by_level: dict[int, PlannedLevel] = {}

    for evidence_level in reversed(range(3)):
        state = episode.state_at(evidence_level)
        actions = state.available_actions
        scores: list[float] = []

        for action in actions:
            features = action_features(
                episode=episode,
                evidence_level=evidence_level,
                action=action,
            )
            score = linear_reward(
                weights=weights,
                features=features,
            )

            if action == INSPECT_ACTION:
                score += planned_by_level[
                    evidence_level + 1
                ].optimal_value

            scores.append(score)

        probabilities = probabilities_from_log_scores(
            tuple(
                inverse_temperature * score
                for score in scores
            )
        )

        planned_by_level[evidence_level] = PlannedLevel(
            evidence_level=evidence_level,
            action_values=tuple(
                ActionValue(
                    action=action,
                    score=score,
                    probability=probability,
                )
                for action, score, probability in zip(
                    actions,
                    scores,
                    probabilities,
                    strict=True,
                )
            ),
        )

    return PlannedEpisode(
        sample_id=episode.sample_id,
        levels=tuple(
            planned_by_level[evidence_level]
            for evidence_level in range(3)
        ),
    )


def _validate_inverse_temperature(
    inverse_temperature: float,
) -> None:
    if not math.isfinite(inverse_temperature):
        raise ValueError(
            "inverse_temperature must be finite"
        )

    if inverse_temperature <= 0.0:
        raise ValueError(
            "inverse_temperature must be positive"
        )