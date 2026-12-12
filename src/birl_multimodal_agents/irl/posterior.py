import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import product

from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.likelihood import (
    DemonstrationPair,
    dataset_log_likelihood,
)


LogPrior = Callable[[RewardWeights], float]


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
    candidate_weights = tuple(candidates)

    if not demonstration_pairs:
        raise ValueError(
            "demonstration dataset cannot be empty"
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

    evaluations: list[
        tuple[RewardWeights, float, float, float]
    ] = []

    for weights in candidate_weights:
        log_likelihood = dataset_log_likelihood(
            pairs=demonstration_pairs,
            weights=weights,
            inverse_temperature=inverse_temperature,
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
            log_likelihood + candidate_log_prior
        )
        evaluations.append(
            (
                weights,
                log_likelihood,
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