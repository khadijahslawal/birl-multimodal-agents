import math
from collections.abc import Iterable

import numpy as np

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.likelihood import (
    DemonstrationPair,
)
from birl_multimodal_agents.irl.posterior import (
    GridPosterior,
    LogPrior,
    infer_grid_posterior_from_log_likelihoods,
)
from birl_multimodal_agents.irl.schema import (
    InferenceEpisode,
)


class VectorizedHardLikelihood:
    """
    Precompute grid policies and score many recovery datasets quickly.

    The calculation is algebraically equivalent to ``plan_episode`` plus
    ``dataset_log_likelihood`` but vectorizes over candidate weights.
    """

    def __init__(
        self,
        episodes: Iterable[InferenceEpisode],
        candidates: Iterable[RewardWeights],
        inverse_temperature: float = 1.0,
    ) -> None:
        self.episodes = tuple(episodes)
        self.candidates = tuple(candidates)

        if not self.episodes:
            raise ValueError("episodes cannot be empty")

        if not self.candidates:
            raise ValueError(
                "candidate grid cannot be empty"
            )

        if len(set(self.candidates)) != len(
            self.candidates
        ):
            raise ValueError(
                "candidate grid cannot contain duplicates"
            )

        if (
            not math.isfinite(inverse_temperature)
            or inverse_temperature <= 0.0
        ):
            raise ValueError(
                "inverse_temperature must be finite and positive"
            )

        sample_ids = tuple(
            episode.sample_id for episode in self.episodes
        )
        if len(set(sample_ids)) != len(sample_ids):
            raise ValueError(
                "episodes must have unique sample IDs"
            )

        self.inverse_temperature = inverse_temperature
        self._episode_index = {
            episode.sample_id: index
            for index, episode in enumerate(self.episodes)
        }
        self._weights = np.asarray(
            [
                weights.as_tuple()
                for weights in self.candidates
            ],
            dtype=float,
        )
        self._log_policies = tuple(
            self._plan_episode_grid(episode)
            for episode in self.episodes
        )

    def log_likelihoods(
        self,
        pairs: Iterable[DemonstrationPair],
    ) -> np.ndarray:
        """
        Return one dataset log likelihood per candidate weight vector.
        """
        demonstration_pairs = tuple(pairs)
        if not demonstration_pairs:
            raise ValueError(
                "demonstration dataset cannot be empty"
            )

        values = np.zeros(len(self.candidates), dtype=float)

        for episode, demonstration in demonstration_pairs:
            demonstration.validate_for(episode)
            try:
                episode_index = self._episode_index[
                    episode.sample_id
                ]
            except KeyError as error:
                raise ValueError(
                    f"unknown episode: {episode.sample_id!r}"
                ) from error

            if episode != self.episodes[episode_index]:
                raise ValueError(
                    "demonstration episode does not match the precomputed episode"
                )

            for level, action in enumerate(
                demonstration.actions
            ):
                actions = episode.state_at(
                    level
                ).available_actions
                action_index = actions.index(action)
                values += self._log_policies[episode_index][
                    level
                ][:, action_index]

        return values

    def posterior(
        self,
        pairs: Iterable[DemonstrationPair],
        log_prior: LogPrior | None = None,
    ) -> GridPosterior:
        return infer_grid_posterior_from_log_likelihoods(
            candidates=self.candidates,
            log_likelihoods=self.log_likelihoods(pairs),
            log_prior=log_prior,
        )

    def _plan_episode_grid(
        self,
        episode: InferenceEpisode,
    ) -> tuple[np.ndarray, ...]:
        information_weights = self._weights[:, 0]
        cost_weights = self._weights[:, 1]
        utility_weights = self._weights[:, 2]
        log_policies: dict[int, np.ndarray] = {}
        optimal_values: dict[int, np.ndarray] = {}

        for level in reversed(range(3)):
            state = episode.state_at(level)
            probabilities = np.asarray(
                state.answer_probabilities,
                dtype=float,
            )
            answer_scores = (
                utility_weights[:, np.newaxis]
                * probabilities[np.newaxis, :]
            )

            if level == 2:
                action_scores = answer_scores
            else:
                next_state = episode.state_at(level + 1)
                information_gain = (
                    state.normalized_entropy
                    - next_state.normalized_entropy
                )
                inspect_score = (
                    information_weights * information_gain
                    - cost_weights
                    + optimal_values[level + 1]
                )
                action_scores = np.concatenate(
                    (
                        inspect_score[:, np.newaxis],
                        answer_scores,
                    ),
                    axis=1,
                )

            optimal_values[level] = np.max(
                action_scores,
                axis=1,
            )
            scaled_scores = (
                self.inverse_temperature * action_scores
            )
            maximum = np.max(
                scaled_scores,
                axis=1,
                keepdims=True,
            )
            log_normalizer = maximum + np.log(
                np.sum(
                    np.exp(scaled_scores - maximum),
                    axis=1,
                    keepdims=True,
                )
            )
            log_policies[level] = (
                scaled_scores - log_normalizer
            )

        return tuple(
            log_policies[level] for level in range(3)
        )
