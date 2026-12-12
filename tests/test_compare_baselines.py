import unittest

import numpy as np

from scripts.compare_baselines import (
    Decision,
    compose,
    fit_logistic,
    score,
    stratified_folds,
)
from tests.irl.test_evaluation import make_record


def decision(level, actions, chosen, probabilities=(0.7, 0.3), question=0):
    return Decision(
        question=question,
        sample_id=f"q{question}",
        category="direct_attributes",
        level=level,
        actions=actions,
        chosen=chosen,
        probabilities=np.asarray(probabilities),
        entropy=0.5,
    )


class CompareBaselinesTests(unittest.TestCase):
    def test_compose_is_a_distribution(self) -> None:
        d = decision(0, ("I", "A", "B"), 0)
        logp = compose(d, 0.3, tau=1.0)
        self.assertAlmostEqual(float(np.exp(logp).sum()), 1.0)
        self.assertAlmostEqual(float(np.exp(logp[0])), 0.3)
        level_two = decision(2, ("A", "B"), 0)
        self.assertAlmostEqual(float(np.exp(compose(level_two, 0.0, 1.0)).sum()), 1.0)

    def test_score_buckets(self) -> None:
        decisions = [
            decision(0, ("I", "A", "B"), 0),
            decision(1, ("I", "A", "B"), 1),
            decision(2, ("A", "B"), 1, question=1),
        ]
        result = score(decisions, lambda d: compose(d, 0.5, 1.0))
        self.assertEqual(result["full_all"]["n"], 3)
        self.assertEqual(result["full_l12"]["n"], 2)
        self.assertEqual(result["stop_l0"]["n"], 1)
        self.assertEqual(result["stop_l1"]["n"], 1)
        self.assertEqual(result["answer_choice"]["n"], 2)
        self.assertAlmostEqual(result["stop_l0"]["mean"], np.log(0.5))
        # answer choice conditions on answering: log 0.7 for option A
        self.assertAlmostEqual(result["answer_choice"]["values"][0], np.log(0.7))

    def test_logistic_recovers_direction(self) -> None:
        rng = np.random.default_rng(0)
        x = np.column_stack([np.ones(400), rng.normal(size=400)])
        y = (rng.random(400) < 1 / (1 + np.exp(-(0.5 + 2.0 * x[:, 1])))).astype(float)
        w = fit_logistic(x, y, ridge=1e-3)
        self.assertGreater(w[1], 1.0)

    def test_folds_partition_questions(self) -> None:
        records = [make_record(f"q{i}", "direct_attributes" if i % 3 else "relative_position") for i in range(23)]
        folds = stratified_folds(records, 5, seed=1)
        self.assertEqual(sorted(i for f in folds for i in f), list(range(23)))
        self.assertTrue(all(f for f in folds))


if __name__ == "__main__":
    unittest.main()
