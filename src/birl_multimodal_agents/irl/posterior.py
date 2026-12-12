import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import product
from typing import Literal

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.likelihood import (
    DemonstrationPair,
    LoggedPolicyPair,
    dataset_log_likelihood,
    logged_policy_dataset_log_likelihood,
)

LogPrior = Callable[[RewardWeights], float]
LogLikelihood = Callable[[RewardWeights], float]
WeightName = Literal[
    "information_gain",
    "inspection_cost",
    "answer_utility",
]


@dataclass(frozen=True)
class GridPosteriorPoint:
    """
    Likelihood, prior, and normalized posterior for one candidate.
    """

    weights: RewardWeights
    log_likelihood: float
    log_prior: float
    posterior_probability: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.log_likelihood):
            raise ValueError(
                "log_likelihood must be finite"
            )

        if (
            math.isnan(self.log_prior)
            or self.log_prior == math.inf
        ):
            raise ValueError(
                "log_prior must be finite or negative infinity"
            )

        if (
            not math.isfinite(
                self.posterior_probability
            )
            or not 0.0
            <= self.posterior_probability
            <= 1.0
        ):
            raise ValueError(
                "posterior_probability must be between "
                "zero and one"
            )


@dataclass(frozen=True)
class GridPosterior:
    """
    A normalized discrete posterior over reward weights.
    """

    points: tuple[GridPosteriorPoint, ...]

    def __post_init__(self) -> None:
        points = tuple(self.points)
        object.__setattr__(self, "points", points)

        if not points:
            raise ValueError(
                "grid posterior cannot be empty"
            )

        weights = tuple(
            point.weights
            for point in points
        )
        if len(set(weights)) != len(weights):
            raise ValueError(
                "grid posterior cannot contain duplicate weights"
            )

        if not math.isclose(
            sum(
                point.posterior_probability
                for point in points
            ),
            1.0,
            abs_tol=1e-9,
        ):
            raise ValueError(
                "posterior probabilities must sum to one"
            )

    @property
    def map_point(self) -> GridPosteriorPoint:
        return max(
            self.points,
            key=lambda point: point.posterior_probability,
        )

    @property
    def map_weights(self) -> RewardWeights:
        return self.map_point.weights

    @property
    def mean_weights(self) -> RewardWeights:
        return RewardWeights(
            information_gain=sum(
                point.weights.information_gain
                * point.posterior_probability
                for point in self.points
            ),
            inspection_cost=sum(
                point.weights.inspection_cost
                * point.posterior_probability
                for point in self.points
            ),
            answer_utility=sum(
                point.weights.answer_utility
                * point.posterior_probability
                for point in self.points
            ),
        )

    def probability_for(
        self,
        weights: RewardWeights,
    ) -> float:
        for point in self.points:
            if point.weights == weights:
                return point.posterior_probability

        raise ValueError(
            "weights are not present in the posterior grid"
        )

    def credible_interval(
        self,
        weight_name: WeightName,
        mass: float = 0.9,
    ) -> tuple[float, float]:
        """
        Return an equal-tailed interval from a discrete marginal.
        """
        if weight_name not in (
            "information_gain",
            "inspection_cost",
            "answer_utility",
        ):
            raise ValueError(
                f"unknown reward weight: {weight_name!r}"
            )

        if not math.isfinite(mass) or not 0.0 < mass < 1.0:
            raise ValueError(
                "credible interval mass must be between zero and one"
            )

        marginal: dict[float, float] = {}
        for point in self.points:
            value = getattr(point.weights, weight_name)
            marginal[value] = (
                marginal.get(value, 0.0)
                + point.posterior_probability
            )

        ordered = tuple(sorted(marginal.items()))
        tail_probability = (1.0 - mass) / 2.0
        return (
            _weighted_quantile(
                ordered,
                tail_probability,
            ),
            _weighted_quantile(
                ordered,
                1.0 - tail_probability,
            ),
        )


def make_weight_grid(
    information_gain_values: Iterable[float],
    inspection_cost_values: Iterable[float],
    answer_utility_values: Iterable[float],
) -> tuple[RewardWeights, ...]:
    """
    Construct the Cartesian product of three weight axes.
    """
    information_gain_axis = _validated_axis(
        information_gain_values,
        name="information_gain_values",
    )
    inspection_cost_axis = _validated_axis(
        inspection_cost_values,
        name="inspection_cost_values",
    )
    answer_utility_axis = _validated_axis(
        answer_utility_values,
        name="answer_utility_values",
    )

    return tuple(
        RewardWeights(
            information_gain=information_gain,
            inspection_cost=inspection_cost,
            answer_utility=answer_utility,
        )
        for (
            information_gain,
            inspection_cost,
            answer_utility,
        ) in product(
            information_gain_axis,
            inspection_cost_axis,
            answer_utility_axis,
        )
    )


def infer_grid_posterior(
    pairs: Iterable[DemonstrationPair],
    candidates: Iterable[RewardWeights],
    inverse_temperature: float = 1.0,
    log_prior: LogPrior | None = None,
) -> GridPosterior:
    """
    Evaluate and normalize a posterior over candidate weights.

    When log_prior is omitted, the candidate grid receives a uniform
    prior.
    """
    demonstration_pairs = tuple(pairs)
    if not demonstration_pairs:
        raise ValueError(
            "demonstration dataset cannot be empty"
        )

    return infer_grid_posterior_from_log_likelihood(
        candidates=candidates,
        log_likelihood=lambda weights: (
            dataset_log_likelihood(
                pairs=demonstration_pairs,
                weights=weights,
                inverse_temperature=inverse_temperature,
            )
        ),
        log_prior=log_prior,
    )


def infer_logged_policy_grid_posterior(
    pairs: Iterable[LoggedPolicyPair],
    candidates: Iterable[RewardWeights],
    inverse_temperature: float = 1.0,
    log_prior: LogPrior | None = None,
) -> GridPosterior:
    """
    Form a generalized posterior from logged VLM policy distributions.

    The objective is the summed expected log probability, equivalent
    to negative cross-entropy up to a constant independent of weights.
    """
    policy_pairs = tuple(pairs)

    if not policy_pairs:
        raise ValueError(
            "logged-policy dataset cannot be empty"
        )

    return infer_grid_posterior_from_log_likelihood(
        candidates=candidates,
        log_likelihood=lambda weights: (
            logged_policy_dataset_log_likelihood(
                pairs=policy_pairs,
                weights=weights,
                inverse_temperature=inverse_temperature,
            )
        ),
        log_prior=log_prior,
    )


def infer_grid_posterior_from_log_likelihood(
    candidates: Iterable[RewardWeights],
    log_likelihood: LogLikelihood,
    log_prior: LogPrior | None = None,
) -> GridPosterior:
    """
    Normalize a discrete posterior for any weight likelihood function.
    """
    candidate_weights = tuple(candidates)
    return infer_grid_posterior_from_log_likelihoods(
        candidates=candidate_weights,
        log_likelihoods=tuple(
            float(log_likelihood(weights))
            for weights in candidate_weights
        ),
        log_prior=log_prior,
    )


def infer_grid_posterior_from_log_likelihoods(
    candidates: Iterable[RewardWeights],
    log_likelihoods: Iterable[float],
    log_prior: LogPrior | None = None,
) -> GridPosterior:
    """
    Normalize a posterior from precomputed candidate log likelihoods.
    """
    candidate_weights = tuple(candidates)
    candidate_log_likelihoods = tuple(
        float(value)
        for value in log_likelihoods
    )

    if not candidate_weights:
        raise ValueError(
            "candidate weight grid cannot be empty"
        )

    if len(set(candidate_weights)) != len(
        candidate_weights
    ):
        raise ValueError(
            "candidate weight grid cannot contain duplicates"
        )

    if len(candidate_log_likelihoods) != len(
        candidate_weights
    ):
        raise ValueError(
            "candidate weights and log likelihoods must have "
            "the same length"
        )

    evaluations: list[
        tuple[RewardWeights, float, float, float]
    ] = []

    for weights, candidate_log_likelihood in zip(
        candidate_weights,
        candidate_log_likelihoods,
        strict=True,
    ):
        if not math.isfinite(candidate_log_likelihood):
            raise ValueError(
                "candidate log likelihood must be finite"
            )

        candidate_log_prior = (
            0.0
            if log_prior is None
            else float(log_prior(weights))
        )

        if (
            math.isnan(candidate_log_prior)
            or candidate_log_prior == math.inf
        ):
            raise ValueError(
                "log prior must be finite or negative infinity"
            )

        log_unnormalized_posterior = (
            candidate_log_likelihood
            + candidate_log_prior
        )
        evaluations.append(
            (
                weights,
                candidate_log_likelihood,
                candidate_log_prior,
                log_unnormalized_posterior,
            )
        )

    maximum_log_posterior = max(
        evaluation[3]
        for evaluation in evaluations
    )

    if not math.isfinite(maximum_log_posterior):
        raise ValueError(
            "at least one candidate must have finite prior support"
        )

    unnormalized_probabilities = tuple(
        math.exp(
            log_unnormalized_posterior
            - maximum_log_posterior
        )
        for (
            _,
            _,
            _,
            log_unnormalized_posterior,
        ) in evaluations
    )
    normalizer = sum(
        unnormalized_probabilities
    )

    return GridPosterior(
        points=tuple(
            GridPosteriorPoint(
                weights=weights,
                log_likelihood=log_likelihood,
                log_prior=candidate_log_prior,
                posterior_probability=(
                    unnormalized_probability
                    / normalizer
                ),
            )
            for (
                (
                    weights,
                    log_likelihood,
                    candidate_log_prior,
                    _,
                ),
                unnormalized_probability,
            ) in zip(
                evaluations,
                unnormalized_probabilities,
                strict=True,
            )
        )
    )


def _weighted_quantile(
    marginal: tuple[tuple[float, float], ...],
    probability: float,
) -> float:
    cumulative = 0.0

    for value, weight in marginal:
        cumulative += weight
        if cumulative >= probability:
            return value

    return marginal[-1][0]


def _validated_axis(
    values: Iterable[float],
    name: str,
) -> tuple[float, ...]:
    axis = tuple(
        float(value)
        for value in values
    )

    if not axis:
        raise ValueError(f"{name} cannot be empty")

    if any(
        not math.isfinite(value)
        for value in axis
    ):
        raise ValueError(
            f"{name} must contain only finite values"
        )

    if len(set(axis)) != len(axis):
        raise ValueError(
            f"{name} cannot contain duplicates"
        )

    return axis
