import math
import unittest

from birl_multimodal_agents.irl.data import (
    ForcedEvidenceRecord,
    ObservedInferenceRecord,
)
from birl_multimodal_agents.irl.evaluation import (
    evaluate_observed_weights,
    fit_observed_posterior,
    split_observed_records,
    summarize_observed_records,
)
from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.schema import (
    EvidenceState,
    InferenceEpisode,
    LoggedActionDistribution,
    LoggedPolicyDemonstration,
    TrajectoryDemonstration,
)


def make_record(
    sample_id: str,
    category: str,
    terminal_action: str = "A",
) -> ObservedInferenceRecord:
    episode = InferenceEpisode(
        sample_id=sample_id,
        category=category,
        states=(
            EvidenceState(0, (0.5, 0.5)),
            EvidenceState(1, (0.8, 0.2)),
            EvidenceState(2, (0.9, 0.1)),
        ),
    )
    demonstration = TrajectoryDemonstration(
        sample_id=sample_id,
        actions=("I", terminal_action),
    )
    policy_demonstration = LoggedPolicyDemonstration(
        sample_id=sample_id,
        steps=(
            LoggedActionDistribution(
                0,
                ("I", "A", "B"),
                (0.7, 0.2, 0.1),
            ),
            LoggedActionDistribution(
                1,
                ("I", "A", "B"),
                (
                    0.1,
                    0.8 if terminal_action == "A" else 0.1,
                    0.8 if terminal_action == "B" else 0.1,
                ),
            ),
        ),
    )
    return ObservedInferenceRecord(
        forced_evidence=ForcedEvidenceRecord(
            episode=episode,
            options=("left", "right"),
            answer_index=0,
        ),
        demonstration=demonstration,
        policy_demonstration=policy_demonstration,
        terminal_correctness=terminal_action == "A",
    )


class InferenceEvaluationTests(unittest.TestCase):
    def test_split_is_stratified_and_reproducible(self) -> None:
        records = tuple(
            make_record(
                sample_id=f"attribute-{index}",
                category="direct_attributes",
            )
            for index in range(6)
        ) + tuple(
            make_record(
                sample_id=f"position-{index}",
                category="relative_position",
            )
            for index in range(4)
        )

        first = split_observed_records(records, 0.25, 7)
        second = split_observed_records(records, 0.25, 7)

        self.assertEqual(first, second)
        train, test = first
        self.assertEqual(len(train), 7)
        self.assertEqual(len(test), 3)
        self.assertEqual(
            {record.episode.category for record in test},
            {"direct_attributes", "relative_position"},
        )

    def test_fits_hard_and_soft_posteriors(self) -> None:
        records = (
            make_record("one", "direct_attributes"),
            make_record("two", "relative_position", "B"),
        )
        candidates = (
            RewardWeights(0.0, 0.0, 0.0),
            RewardWeights(1.0, 0.5, 2.0),
        )

        hard = fit_observed_posterior(
            records,
            candidates,
            "hard",
        )
        soft = fit_observed_posterior(
            records,
            candidates,
            "soft",
        )

        self.assertAlmostEqual(
            sum(
                point.posterior_probability
                for point in hard.points
            ),
            1.0,
        )
        self.assertAlmostEqual(
            sum(
                point.posterior_probability
                for point in soft.points
            ),
            1.0,
        )

    def test_evaluation_reports_both_objectives(self) -> None:
        records = (
            make_record("one", "direct_attributes"),
        )
        metrics = evaluate_observed_weights(
            records,
            RewardWeights(1.0, 0.5, 2.0),
        )

        self.assertIsNotNone(metrics)
        assert metrics is not None
        self.assertTrue(
            math.isfinite(
                metrics[
                    "hard_mean_action_log_likelihood"
                ]
            )
        )
        self.assertTrue(
            math.isfinite(
                metrics[
                    "soft_mean_state_log_likelihood"
                ]
            )
        )

    def test_summary_preserves_behavioral_counts(self) -> None:
        records = (
            make_record("one", "direct_attributes"),
            make_record("two", "relative_position", "B"),
        )

        summary = summarize_observed_records(records)

        self.assertEqual(summary["overall"]["count"], 2)
        self.assertEqual(
            summary["by_correctness"]["correct"]["count"],
            1,
        )
        self.assertEqual(
            summary["by_correctness"]["incorrect"]["count"],
            1,
        )


if __name__ == "__main__":
    unittest.main()
