import math
import random
from collections import defaultdict
from collections.abc import Iterable
from typing import Literal

from birl_multimodal_agents.irl.data import (
    ObservedInferenceRecord,
)
from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.likelihood import (
    mean_action_log_likelihood,
    mean_logged_policy_log_likelihood,
)
from birl_multimodal_agents.irl.posterior import (
    GridPosterior,
    infer_grid_posterior,
    infer_logged_policy_grid_posterior,
)

LikelihoodKind = Literal["hard", "soft"]


def split_observed_records(
    records: Iterable[ObservedInferenceRecord],
    test_fraction: float,
    seed: int,
) -> tuple[
    tuple[ObservedInferenceRecord, ...],
    tuple[ObservedInferenceRecord, ...],
]:
    """
    Make a reproducible question-level split stratified by category.
    """
    observed = tuple(records)

    if not observed:
        raise ValueError("observed records cannot be empty")

    if (
        not math.isfinite(test_fraction)
        or not 0.0 <= test_fraction < 1.0
    ):
        raise ValueError(
            "test_fraction must be between zero and one"
        )

    sample_ids = tuple(record.sample_id for record in observed)
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(
            "observed records must have unique sample IDs"
        )

    if test_fraction == 0.0:
        return observed, ()

    by_category: dict[
        str,
        list[ObservedInferenceRecord],
    ] = defaultdict(list)
    for record in observed:
        by_category[record.episode.category].append(record)

    rng = random.Random(seed)
    test_sample_ids: set[str] = set()

    for category in sorted(by_category):
        category_records = list(by_category[category])
        rng.shuffle(category_records)

        if len(category_records) == 1:
            test_count = 0
        else:
            test_count = round(
                len(category_records) * test_fraction
            )
            test_count = max(
                1,
                min(len(category_records) - 1, test_count),
            )

        test_sample_ids.update(
            record.sample_id
            for record in category_records[:test_count]
        )

    train = tuple(
        record
        for record in observed
        if record.sample_id not in test_sample_ids
    )
    test = tuple(
        record
        for record in observed
        if record.sample_id in test_sample_ids
    )

    if not train or not test:
        raise ValueError(
            "test_fraction must produce nonempty train and test sets"
        )

    return train, test


def fit_observed_posterior(
    records: Iterable[ObservedInferenceRecord],
    candidates: Iterable[RewardWeights],
    likelihood: LikelihoodKind,
    inverse_temperature: float = 1.0,
) -> GridPosterior:
    """
    Fit either selected-action BIRL or the logged-policy objective.
    """
    observed = tuple(records)

    if not observed:
        raise ValueError("observed records cannot be empty")

    if likelihood == "hard":
        return infer_grid_posterior(
            pairs=(record.pair for record in observed),
            candidates=candidates,
            inverse_temperature=inverse_temperature,
        )

    if likelihood == "soft":
        return infer_logged_policy_grid_posterior(
            pairs=(
                record.policy_pair
                for record in observed
            ),
            candidates=candidates,
            inverse_temperature=inverse_temperature,
        )

    raise ValueError(
        f"unsupported likelihood kind: {likelihood!r}"
    )


def evaluate_observed_weights(
    records: Iterable[ObservedInferenceRecord],
    weights: RewardWeights,
    inverse_temperature: float = 1.0,
) -> dict[str, float] | None:
    """
    Evaluate the same weights under both observation objectives.
    """
    observed = tuple(records)
    if not observed:
        return None

    return {
        "hard_mean_action_log_likelihood": (
            mean_action_log_likelihood(
                pairs=(record.pair for record in observed),
                weights=weights,
                inverse_temperature=inverse_temperature,
            )
        ),
        "soft_mean_state_log_likelihood": (
            mean_logged_policy_log_likelihood(
                pairs=(
                    record.policy_pair
                    for record in observed
                ),
                weights=weights,
                inverse_temperature=inverse_temperature,
            )
        ),
    }


def summarize_observed_records(
    records: Iterable[ObservedInferenceRecord],
) -> dict[str, object]:
    observed = tuple(records)

    def metrics(
        subset: tuple[ObservedInferenceRecord, ...],
    ) -> dict[str, int | float]:
        return {
            "count": len(subset),
            "decision_count": sum(
                len(record.demonstration.actions)
                for record in subset
            ),
            "accuracy": (
                sum(
                    record.terminal_correctness
                    for record in subset
                )
                / len(subset)
                if subset
                else 0.0
            ),
            "mean_inspections": (
                sum(
                    record.demonstration.inspection_count
                    for record in subset
                )
                / len(subset)
                if subset
                else 0.0
            ),
        }

    categories = sorted(
        {record.episode.category for record in observed}
    )
    inspection_counts = sorted(
        {
            record.demonstration.inspection_count
            for record in observed
        }
    )

    return {
        "overall": metrics(observed),
        "by_category": {
            category: metrics(
                tuple(
                    record
                    for record in observed
                    if record.episode.category == category
                )
            )
            for category in categories
        },
        "by_correctness": {
            label: metrics(
                tuple(
                    record
                    for record in observed
                    if record.terminal_correctness
                    is correctness
                )
            )
            for label, correctness in (
                ("correct", True),
                ("incorrect", False),
            )
        },
        "by_inspection_count": {
            str(inspection_count): metrics(
                tuple(
                    record
                    for record in observed
                    if record.demonstration.inspection_count
                    == inspection_count
                )
            )
            for inspection_count in inspection_counts
        },
    }
