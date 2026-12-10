import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from birl_multimodal_agents.data.schema import VStarExample
from birl_multimodal_agents.envs.config import (
    EvidenceConfig,
    LevelConfig,
)
from birl_multimodal_agents.envs.evidence import EvidenceProvider
from birl_multimodal_agents.envs.runtime import VStarEvidenceRuntime
from birl_multimodal_agents.trajectories.collector import (
    CollectedRollout,
    SequentialRolloutCollector,
)
from birl_multimodal_agents.trajectories.schema import (
    ActionValue,
    AnswerUncertainty,
    EpisodeTrajectory,
    TrajectoryStep,
)


def make_example(
    root: Path,
    sample_id: str,
    answer_index: int,
) -> VStarExample:
    image_path = root / f"{sample_id}.jpg"
    Image.new(
        "RGB",
        (120, 80),
        "#7599b6",
    ).save(image_path)

    return VStarExample(
        sample_id=sample_id,
        category="relative_position",
        image_path=image_path,
        target_objects=("left object", "right object"),
        bboxes_xy_wh=(
            (10.0, 30.0, 10.0, 10.0),
            (90.0, 30.0, 10.0, 10.0),
        ),
        question="Which side contains the target?",
        options=("left", "right"),
        answer_index=answer_index,
    )


def make_runtime(
    root: Path,
) -> VStarEvidenceRuntime:
    examples = (
        make_example(root, "example-1", answer_index=0),
        make_example(root, "example-2", answer_index=1),
        make_example(root, "example-3", answer_index=0),
    )

    config = EvidenceConfig(
        version="test-evidence-v1",
        level0=LevelConfig(
            crop="full",
            context_scale=1.0,
            max_side=48,
        ),
        level1=LevelConfig(
            crop="target_union",
            context_scale=3.0,
            max_side=96,
        ),
        level2=LevelConfig(
            crop="target_union",
            context_scale=1.5,
            max_side=None,
        ),
        interpolation="bicubic",
    )

    return VStarEvidenceRuntime(
        examples=examples,
        provider=EvidenceProvider(config),
    )


def make_trajectory(
    example: VStarExample,
) -> EpisodeTrajectory:
    probabilities = (0.75, 0.25)
    entropy = -sum(
        probability * math.log(probability)
        for probability in probabilities
    ) / math.log(len(probabilities))

    selected_action = (
        "A"
        if example.answer_index == 0
        else "B"
    )

    step = TrajectoryStep(
        sample_id=example.sample_id,
        evidence_level=0,
        available_actions=("I", "A", "B"),
        answer_uncertainty=AnswerUncertainty(
            predicted_index=0,
            probabilities=probabilities,
            top_probability=0.75,
            margin=0.5,
            normalized_entropy=entropy,
            raw_response="A",
        ),
        action_values=(
            ActionValue(
                action="I",
                score=0.0,
                probability=0.0,
            ),
            ActionValue(
                action="A",
                score=(
                    1.0
                    if selected_action == "A"
                    else 0.0
                ),
                probability=(
                    1.0
                    if selected_action == "A"
                    else 0.0
                ),
            ),
            ActionValue(
                action="B",
                score=(
                    1.0
                    if selected_action == "B"
                    else 0.0
                ),
                probability=(
                    1.0
                    if selected_action == "B"
                    else 0.0
                ),
            ),
        ),
        selected_action=selected_action,
        terminal_correctness=True,
    )

    return EpisodeTrajectory(
        sample_id=example.sample_id,
        steps=(step,),
    )


class FakeEpisodeRunner:
    def __init__(
        self,
        examples: tuple[VStarExample, ...],
    ) -> None:
        self.examples_by_id = {
            example.sample_id: example
            for example in examples
        }
        self.calls: list[str] = []

    def run(
        self,
        sample_id: str,
    ) -> EpisodeTrajectory:
        self.calls.append(sample_id)
        return make_trajectory(
            self.examples_by_id[sample_id]
        )


class MismatchedEpisodeRunner:
    def __init__(
        self,
        trajectory: EpisodeTrajectory,
    ) -> None:
        self.trajectory = trajectory

    def run(
        self,
        sample_id: str,
    ) -> EpisodeTrajectory:
        return self.trajectory


class SequentialRolloutCollectorTests(unittest.TestCase):
    def test_collects_every_example_in_runtime_order(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runtime = make_runtime(root)
            runner = FakeEpisodeRunner(runtime.examples)
            collector = SequentialRolloutCollector(
                runtime=runtime,
                runner=runner,
            )

            rollouts = collector.collect()

        self.assertEqual(
            tuple(
                rollout.sample_id
                for rollout in rollouts
            ),
            (
                "example-1",
                "example-2",
                "example-3",
            ),
        )
        self.assertEqual(
            runner.calls,
            [
                "example-1",
                "example-2",
                "example-3",
            ],
        )

    def test_iter_rollouts_is_lazy(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runtime = make_runtime(root)
            runner = FakeEpisodeRunner(runtime.examples)
            collector = SequentialRolloutCollector(
                runtime=runtime,
                runner=runner,
            )

            iterator = collector.iter_rollouts()

            self.assertEqual(runner.calls, [])

            first_rollout = next(iterator)

        self.assertEqual(
            first_rollout.sample_id,
            "example-1",
        )
        self.assertEqual(
            runner.calls,
            ["example-1"],
        )

    def test_limit_selects_prefix(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runtime = make_runtime(root)
            runner = FakeEpisodeRunner(runtime.examples)
            collector = SequentialRolloutCollector(
                runtime=runtime,
                runner=runner,
            )

            rollouts = collector.collect(limit=2)

        self.assertEqual(
            tuple(
                rollout.sample_id
                for rollout in rollouts
            ),
            ("example-1", "example-2"),
        )

    def test_explicit_sample_ids_preserve_requested_order(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runtime = make_runtime(root)
            runner = FakeEpisodeRunner(runtime.examples)
            collector = SequentialRolloutCollector(
                runtime=runtime,
                runner=runner,
            )

            rollouts = collector.collect(
                sample_ids=(
                    "example-3",
                    "example-1",
                )
            )

        self.assertEqual(
            tuple(
                rollout.sample_id
                for rollout in rollouts
            ),
            ("example-3", "example-1"),
        )

    def test_rejects_invalid_selection_arguments(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runtime = make_runtime(root)
            runner = FakeEpisodeRunner(runtime.examples)
            collector = SequentialRolloutCollector(
                runtime=runtime,
                runner=runner,
            )

            with self.assertRaisesRegex(
                ValueError,
                "limit must be positive",
            ):
                collector.collect(limit=0)

            with self.assertRaisesRegex(
                ValueError,
                "sample_ids cannot be empty",
            ):
                collector.collect(sample_ids=())

            with self.assertRaisesRegex(
                ValueError,
                "cannot contain duplicates",
            ):
                collector.collect(
                    sample_ids=(
                        "example-1",
                        "example-1",
                    )
                )

            with self.assertRaisesRegex(
                KeyError,
                "Unknown V\\*Bench sample ID",
            ):
                collector.collect(
                    sample_ids=("missing",)
                )

    def test_rejects_mismatched_trajectory(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            runtime = make_runtime(root)
            wrong_trajectory = make_trajectory(
                runtime.examples[1]
            )
            collector = SequentialRolloutCollector(
                runtime=runtime,
                runner=MismatchedEpisodeRunner(
                    wrong_trajectory
                ),
            )

            with self.assertRaisesRegex(
                ValueError,
                "sample IDs must match",
            ):
                collector.collect(
                    sample_ids=("example-1",)
                )


if __name__ == "__main__":
    unittest.main()