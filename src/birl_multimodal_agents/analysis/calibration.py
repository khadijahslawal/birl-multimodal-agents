"""Calibration of forced-answer probabilities at each evidence level.

All metrics use the forced-answer distribution p over the K answer choices
(K = 2 or 4). For question i with correct answer y_i:

    prediction      y_hat_i = argmax_k p_ik (first index on ties)
    confidence      c_i     = max_k p_ik
    correct         z_i     = 1[y_hat_i = y_i]

    Brier (multiclass)  = mean_i sum_k (p_ik - 1[k = y_i])^2        in [0, 2]
    NLL                 = mean_i -log max(p_iy_i, eps)
    ECE                 = sum_b |S_b|/N * |acc(S_b) - conf(S_b)|
    MCE                 = max_b |acc(S_b) - conf(S_b)|  over non-empty bins

ECE and MCE are top-label (confidence) calibration, reported with
equal-width bins on [0, 1] and with equal-mass bins (sorted by confidence).
"""

import json
import math
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

BinningScheme = Literal["equal_width", "equal_mass"]
DEFAULT_EPSILON = 1e-12


@dataclass(frozen=True)
class CalibrationRecord:
    """One forced-answer prediction at one evidence level."""

    sample_id: str
    category: str
    evidence_level: int
    probabilities: tuple[float, ...]
    answer_index: int

    def __post_init__(self) -> None:
        probabilities = tuple(float(p) for p in self.probabilities)
        object.__setattr__(self, "probabilities", probabilities)
        if len(probabilities) < 2:
            raise ValueError("at least two answer probabilities are required")
        if any(not math.isfinite(p) or p < 0.0 for p in probabilities):
            raise ValueError("probabilities must be finite and non-negative")
        if not math.isclose(sum(probabilities), 1.0, abs_tol=1e-6):
            raise ValueError("probabilities must sum to one")
        if not 0 <= self.answer_index < len(probabilities):
            raise ValueError("answer_index is out of range")

    @property
    def predicted_index(self) -> int:
        return max(range(len(self.probabilities)), key=self.probabilities.__getitem__)

    @property
    def confidence(self) -> float:
        return max(self.probabilities)

    @property
    def correct(self) -> bool:
        return self.predicted_index == self.answer_index


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float | None
    accuracy: float | None

    @property
    def gap(self) -> float | None:
        if self.count == 0:
            return None
        return abs(self.accuracy - self.mean_confidence)


# ---------------------------------------------------------------- loading


def load_calibration_records(path: Path) -> tuple[CalibrationRecord, ...]:
    """Read forced-evidence `predictions.jsonl` from run_evidence_baseline.py."""
    records: list[CalibrationRecord] = []
    seen: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                values = json.loads(line)
                record = CalibrationRecord(
                    sample_id=values["sample_id"],
                    category=values["category"],
                    evidence_level=int(values["evidence"]["level"]),
                    probabilities=tuple(values["prediction"]["probabilities"]),
                    answer_index=int(values["answer"]["index"]),
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(f"{path}:{line_number}: invalid record ({error})") from error
            key = (record.sample_id, record.evidence_level)
            if key in seen:
                raise ValueError(f"{path}:{line_number}: duplicate {key}")
            seen.add(key)
            records.append(record)
    if not records:
        raise ValueError(f"{path}: no records")
    return tuple(records)


# ---------------------------------------------------------------- metrics


def brier_score(records: Sequence[CalibrationRecord]) -> float:
    _require(records)
    return _mean(
        sum(
            (p - (1.0 if k == r.answer_index else 0.0)) ** 2
            for k, p in enumerate(r.probabilities)
        )
        for r in records
    )


def negative_log_likelihood(
    records: Sequence[CalibrationRecord],
    epsilon: float = DEFAULT_EPSILON,
) -> float:
    _require(records)
    return _mean(-math.log(max(r.probabilities[r.answer_index], epsilon)) for r in records)


def accuracy(records: Sequence[CalibrationRecord]) -> float:
    _require(records)
    return _mean(1.0 if r.correct else 0.0 for r in records)


def mean_confidence(records: Sequence[CalibrationRecord]) -> float:
    _require(records)
    return _mean(r.confidence for r in records)


def reliability_bins(
    records: Sequence[CalibrationRecord],
    number_of_bins: int = 10,
    scheme: BinningScheme = "equal_width",
) -> tuple[ReliabilityBin, ...]:
    """Group predictions by confidence.

    equal_width: bins [0, 1/B), ..., [(B-1)/B, 1]; the last bin includes 1.
    equal_mass:  sort by confidence and cut into B groups whose sizes differ
                 by at most one; bin edges are the min/max confidence inside.
    """
    _require(records)
    if number_of_bins < 1:
        raise ValueError("number_of_bins must be positive")

    if scheme == "equal_width":
        groups: list[list[CalibrationRecord]] = [[] for _ in range(number_of_bins)]
        for r in records:
            index = min(int(r.confidence * number_of_bins), number_of_bins - 1)
            groups[index].append(r)
        edges = [(b / number_of_bins, (b + 1) / number_of_bins) for b in range(number_of_bins)]
    elif scheme == "equal_mass":
        ordered = sorted(records, key=lambda r: r.confidence)
        n = len(ordered)
        bins = min(number_of_bins, n)
        groups = [ordered[(b * n) // bins:((b + 1) * n) // bins] for b in range(bins)]
        edges = [(g[0].confidence, g[-1].confidence) for g in groups]
    else:
        raise ValueError(f"unknown binning scheme: {scheme!r}")

    return tuple(
        ReliabilityBin(
            lower=lower,
            upper=upper,
            count=len(group),
            mean_confidence=mean_confidence(group) if group else None,
            accuracy=accuracy(group) if group else None,
        )
        for (lower, upper), group in zip(edges, groups, strict=True)
    )


def expected_calibration_error(
    records: Sequence[CalibrationRecord],
    number_of_bins: int = 10,
    scheme: BinningScheme = "equal_width",
) -> float:
    bins = reliability_bins(records, number_of_bins, scheme)
    total = sum(b.count for b in bins)
    return sum(b.count / total * b.gap for b in bins if b.count)


def maximum_calibration_error(
    records: Sequence[CalibrationRecord],
    number_of_bins: int = 10,
    scheme: BinningScheme = "equal_width",
) -> float:
    return max(b.gap for b in reliability_bins(records, number_of_bins, scheme) if b.count)


# ---------------------------------------------------------------- summaries


def summarize_calibration(
    records: Sequence[CalibrationRecord],
    number_of_bins: int = 10,
    high_confidence_threshold: float = 0.99,
) -> dict[str, Any]:
    """All point metrics for one group of predictions."""
    _require(records)
    errors = [r for r in records if not r.correct]
    return {
        "count": len(records),
        "accuracy": accuracy(records),
        "mean_confidence": mean_confidence(records),
        "overconfidence": mean_confidence(records) - accuracy(records),
        "brier": brier_score(records),
        "nll": negative_log_likelihood(records),
        "ece_equal_width": expected_calibration_error(records, number_of_bins, "equal_width"),
        "ece_equal_mass": expected_calibration_error(records, number_of_bins, "equal_mass"),
        "mce_equal_width": maximum_calibration_error(records, number_of_bins, "equal_width"),
        "error_count": len(errors),
        "mean_confidence_when_wrong": mean_confidence(errors) if errors else None,
        "confident_errors": sum(r.confidence >= high_confidence_threshold for r in errors),
        "high_confidence_threshold": high_confidence_threshold,
    }


def bootstrap_intervals(
    records: Sequence[CalibrationRecord],
    metrics: dict[str, Callable[[Sequence[CalibrationRecord]], float]],
    number_of_resamples: int = 1000,
    credible_mass: float = 0.9,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Percentile intervals from resampling questions with replacement.

    Within one evidence level each question appears once, so resampling
    records here is resampling questions.
    """
    _require(records)
    if number_of_resamples < 1:
        raise ValueError("number_of_resamples must be positive")
    if not 0.0 < credible_mass < 1.0:
        raise ValueError("credible_mass must be in (0, 1)")
    rng = random.Random(seed)
    population = list(records)
    draws: dict[str, list[float]] = {name: [] for name in metrics}
    for _ in range(number_of_resamples):
        sample = rng.choices(population, k=len(population))
        for name, metric in metrics.items():
            draws[name].append(metric(sample))
    tail = (1.0 - credible_mass) / 2.0
    return {
        name: (_quantile(values, tail), _quantile(values, 1.0 - tail))
        for name, values in draws.items()
    }


def group_records(
    records: Iterable[CalibrationRecord],
    key: Callable[[CalibrationRecord], Any],
) -> dict[Any, tuple[CalibrationRecord, ...]]:
    groups: dict[Any, list[CalibrationRecord]] = {}
    for r in records:
        groups.setdefault(key(r), []).append(r)
    return {k: tuple(v) for k, v in sorted(groups.items())}


# ---------------------------------------------------------------- helpers


def _require(records: Sequence[CalibrationRecord]) -> None:
    if not records:
        raise ValueError("records cannot be empty")


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values)


def _quantile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)
