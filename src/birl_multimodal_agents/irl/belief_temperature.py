"""BIRL with an inferred belief temperature.

The agent's forced-answer beliefs p_l are raised to 1/T before entering the
reward, at Level 0 with temperature T0 and at Levels 1-2 with T12:

    p~_l(k) proportional to p_l(k) ** (1 / T_l)

T = 1 is the original model (raw beliefs). T > 1 flattens the belief, so the
agent acts less confident than its forced answer says; T < 1 sharpens it. The
tempered belief feeds both answer utility and information gain (through the
normalized entropy), so T changes the value of answering now and of looking
again.

The weights and temperatures are fitted jointly on a grid. Policies depend only
on the beliefs and the temperatures, so for each temperature pair one
VectorizedHardLikelihood is built and reused for every demonstration set.
"""

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from birl_multimodal_agents.irl.features import RewardWeights
from birl_multimodal_agents.irl.schema import EvidenceState, InferenceEpisode
from birl_multimodal_agents.irl.vectorized import VectorizedHardLikelihood
from birl_multimodal_agents.trajectories.schema import INSPECT_ACTION

EPSILON = 1e-12


def temper(probabilities: Sequence[float], temperature: float) -> tuple[float, ...]:
    """Return p ** (1 / temperature), renormalised."""
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("temperature must be finite and positive")
    logits = np.log(np.clip(np.asarray(probabilities, dtype=float), EPSILON, None)) / temperature
    logits -= logits.max()
    scaled = np.exp(logits)
    scaled /= scaled.sum()
    return tuple(float(value) for value in scaled)


def tempered_episode(
    episode: InferenceEpisode,
    level0_temperature: float,
    later_temperature: float,
) -> InferenceEpisode:
    """Episode whose beliefs are tempered: T0 at Level 0, T12 at Levels 1 and 2."""
    states = tuple(
        EvidenceState(
            level,
            temper(
                episode.state_at(level).answer_probabilities,
                level0_temperature if level == 0 else later_temperature,
            ),
        )
        for level in range(3)
    )
    return InferenceEpisode(sample_id=episode.sample_id, category=episode.category, states=states)


@dataclass(frozen=True)
class TemperaturePolicies:
    """Grid policies for one (T0, T12) pair."""

    level0_temperature: float
    later_temperature: float
    model: VectorizedHardLikelihood

    def episode_index(self, sample_id: str) -> int:
        return self.model._episode_index[sample_id]

    def log_policy(self, sample_id: str, level: int) -> np.ndarray:
        """[candidate, action] log probabilities at one state."""
        return self.model._log_policies[self.episode_index(sample_id)][level]

    def per_episode_log_likelihoods(
        self,
        demonstrations: Mapping[str, Sequence[str]],
        order: Sequence[str],
        levels: Sequence[int] = (0, 1, 2),
    ) -> np.ndarray:
        """[episode in `order`, candidate] summed log likelihood over `levels`."""
        allowed = set(levels)
        out = np.zeros((len(order), len(self.model.candidates)), dtype=np.float64)
        for row, sample_id in enumerate(order):
            index = self.episode_index(sample_id)
            episode = self.model.episodes[index]
            for level, action in enumerate(demonstrations[sample_id]):
                if level in allowed:
                    action_index = episode.state_at(level).available_actions.index(action)
                    out[row] += self.model._log_policies[index][level][:, action_index]
        return out

    def mean_level0_inspection(self) -> np.ndarray:
        """Mean Level 0 INSPECT probability over episodes, per candidate."""
        total = np.zeros(len(self.model.candidates))
        for index, episode in enumerate(self.model.episodes):
            action_index = episode.state_at(0).available_actions.index(INSPECT_ACTION)
            total += np.exp(self.model._log_policies[index][0][:, action_index])
        return total / len(self.model.episodes)


def iterate_temperature_policies(
    episodes: Iterable[InferenceEpisode],
    candidates: Sequence[RewardWeights],
    level0_temperatures: Sequence[float],
    later_temperatures: Sequence[float],
    inverse_temperature: float = 1.0,
) -> Iterator[tuple[int, int, TemperaturePolicies]]:
    """Yield (i0, i12, policies) for every temperature pair, one at a time.

    Only one pair's policies are held in memory at once.
    """
    base = tuple(episodes)
    for i0, t0 in enumerate(level0_temperatures):
        for i12, t12 in enumerate(later_temperatures):
            tempered = tuple(tempered_episode(e, t0, t12) for e in base)
            model = VectorizedHardLikelihood(
                episodes=tempered,
                candidates=candidates,
                inverse_temperature=inverse_temperature,
            )
            yield i0, i12, TemperaturePolicies(t0, t12, model)


def joint_posterior(log_likelihood: np.ndarray) -> np.ndarray:
    """Normalise a log-likelihood array of any shape into a posterior (uniform prior on the grid)."""
    shifted = np.exp(log_likelihood - np.max(log_likelihood))
    return shifted / shifted.sum()


def marginal_interval(values: Sequence[float], probabilities: np.ndarray, mass: float = 0.9) -> tuple[float, float]:
    """Equal-tailed interval of a discrete marginal over sorted grid values."""
    order = np.argsort(values)
    v = np.asarray(values, dtype=float)[order]
    p = np.asarray(probabilities, dtype=float)[order]
    cdf = np.cumsum(p) / p.sum()
    tail = (1.0 - mass) / 2.0
    low = v[int(np.searchsorted(cdf, tail, side="left"))]
    high = v[int(min(np.searchsorted(cdf, 1.0 - tail, side="left"), len(v) - 1))]
    return float(low), float(high)
