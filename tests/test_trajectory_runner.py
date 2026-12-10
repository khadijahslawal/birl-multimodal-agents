import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from birl_multimodal_agents.data.schema import (
    EvidenceObservation,
    VStarExample,
)
from birl_multimodal_agents.envs.config import (
    EvidenceConfig,
    LevelConfig,
)
from birl_multimodal_agents.envs.evidence import EvidenceProvider
from birl_multimodal_agents.envs.runtime import VStarEvidenceRuntime
from birl_multimodal_agents.envs.sequential import (
    SequentialEvidenceEnvironment,
)
from birl_multimodal_agents.models.base import (
    ActionPrediction,
    ModelPrediction,
)
from birl_multimodal_agents.trajectories.runner import (
    SequentialEpisodeRunner,
)
from birl_multimodal_agents.trajectories.schema import (
    ActionCode,
    ActionValue,
    EpisodeTrajectory,
)


class FixedAnswerModel:
    name = "fixed-answer"
    is_oracle = False

    def __init__(
        self,
        probabilities: tuple[float, ...],
    ) -> None:
        self.probabilities = probabilities
        self.called_levels: list[int] = []

    def predict(
        self,
        example: VStarExample,
        observation: EvidenceObservation,
    ) -> ModelPrediction:
        self.called_levels.append(observation.level)

        predicted_index = max(
            range(len(self.probabilities)),
            key=self.probabilities.__getitem__,
        )

        return ModelPrediction(
            predicted_index=predicted_index,
            probabilities=self.probabilities,
            raw_response=chr(
                ord("A") + predicted_index
            ),
        )


class ScriptedPolicyModel:
    name = "scripted-policy"

    def __init__(
        self,
        selected_actions: tuple[ActionCode, ...],
    ) -> None:
        self.selected_actions = selected_actions
        self.calls: list[
            tuple[int, tuple[ActionCode, ...]]
        ] = []

    def predict_action(
        self,
        example: VStarExample,
        observation: EvidenceObservation,
        available_actions: tuple[ActionCode, ...],
    ) -> ActionPrediction:
        call_index = len(self.calls)

        if call_index >= len(self.selected_actions):
            raise RuntimeError(
                "scripted policy ran out of actions"
            )

        selected_action = self.selected_actions[call_index]
        self.calls.append(
            (observation.level, available_actions)
        )

        if selected_action not in available_actions:
            raise ValueError(
                f"Scripted action {selected_action!r} is unavailable"
            )

        action_values = tuple(
            ActionValue(
                action=action,
                score=(
                    1.0
                    if action == selected_action
                    else 0.0
                ),
                probability=(
                    1.0
                    if action == selected_action
                    else 0.0
                ),
            )
            for action in available_actions
        )

        return ActionPrediction(
            action_values=action_values,
            selected_action=selected_action,
        )


def make_example(
    root: Path,
    answer_index: int = 1,
) -> VStarExample:
    image_path = root / "example-1.jpg"
    Image.new(
        "RGB",
        (120, 80),
        "#7599b6",
    ).save(image_path)

    return VStarExample(
        sample_id="example-1",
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


def make_environment(
    root: Path,
    example: VStarExample,
) -> SequentialEvidenceEnvironment:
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

    runtime = VStarEvidenceRuntime(
        examples=(example,),
        provider=EvidenceProvider(config),
    )
    return SequentialEvidenceEnvironment(runtime)


class SequentialEpisodeRunnerTests(unittest.TestCase):
    def test_immediate_correct_answer(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(
                root,
                answer_index=1,
            )
            answer_model = FixedAnswerModel((0.3, 0.7))
            policy_model = ScriptedPolicyModel(("B",))
            runner = SequentialEpisodeRunner(
                environment=make_environment(root, example),
                answer_model=answer_model,
                policy_model=policy_model,
            )

            trajectory = runner.run(example.sample_id)

        self.assertEqual(len(trajectory.steps), 1)
        self.assertEqual(
            trajectory.terminal_step.evidence_level,
            0,
        )
        self.assertEqual(
            trajectory.terminal_step.selected_action,
            "B",
        )
        self.assertTrue(
            trajectory.terminal_correctness
        )
        self.assertEqual(trajectory.inspection_count, 0)

    def test_one_inspection_then_incorrect_answer(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(
                root,
                answer_index=1,
            )
            answer_model = FixedAnswerModel((0.4, 0.6))
            policy_model = ScriptedPolicyModel(
                ("I", "A")
            )
            runner = SequentialEpisodeRunner(
                environment=make_environment(root, example),
                answer_model=answer_model,
                policy_model=policy_model,
            )

            trajectory = runner.run(example.sample_id)

        self.assertEqual(
            tuple(
                step.evidence_level
                for step in trajectory.steps
            ),
            (0, 1),
        )
        self.assertEqual(
            tuple(
                step.selected_action
                for step in trajectory.steps
            ),
            ("I", "A"),
        )
        self.assertEqual(trajectory.inspection_count, 1)
        self.assertFalse(
            trajectory.terminal_correctness
        )

    def test_two_inspections_then_level_two_answer(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(
                root,
                answer_index=1,
            )
            answer_model = FixedAnswerModel((0.2, 0.8))
            policy_model = ScriptedPolicyModel(
                ("I", "I", "B")
            )
            runner = SequentialEpisodeRunner(
                environment=make_environment(root, example),
                answer_model=answer_model,
                policy_model=policy_model,
            )

            trajectory = runner.run(example.sample_id)

        self.assertEqual(
            tuple(
                step.evidence_level
                for step in trajectory.steps
            ),
            (0, 1, 2),
        )
        self.assertEqual(
            tuple(
                step.selected_action
                for step in trajectory.steps
            ),
            ("I", "I", "B"),
        )
        self.assertEqual(trajectory.inspection_count, 2)
        self.assertTrue(
            trajectory.terminal_correctness
        )

        self.assertEqual(
            policy_model.calls,
            [
                (0, ("I", "A", "B")),
                (1, ("I", "A", "B")),
                (2, ("A", "B")),
            ],
        )
        self.assertEqual(
            answer_model.called_levels,
            [0, 1, 2],
        )

    def test_records_answer_uncertainty_at_every_step(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(root)
            runner = SequentialEpisodeRunner(
                environment=make_environment(root, example),
                answer_model=FixedAnswerModel((0.25, 0.75)),
                policy_model=ScriptedPolicyModel(
                    ("I", "B")
                ),
            )

            trajectory = runner.run(example.sample_id)

        for step in trajectory.steps:
            self.assertEqual(
                step.answer_uncertainty.probabilities,
                (0.25, 0.75),
            )
            self.assertEqual(
                step.answer_uncertainty.top_probability,
                0.75,
            )
            self.assertAlmostEqual(
                step.answer_uncertainty.margin,
                0.5,
            )

    def test_rejects_wrong_number_of_answer_probabilities(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(root)
            policy_model = ScriptedPolicyModel(("B",))
            runner = SequentialEpisodeRunner(
                environment=make_environment(root, example),
                answer_model=FixedAnswerModel(
                    (0.2, 0.3, 0.5)
                ),
                policy_model=policy_model,
            )

            with self.assertRaisesRegex(
                ValueError,
                "3 answer probabilities for 2 choices",
            ):
                runner.run(example.sample_id)

        self.assertEqual(policy_model.calls, [])

    def test_episode_schema_rejects_incomplete_trajectory(
        self,
    ) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(root)
            runner = SequentialEpisodeRunner(
                environment=make_environment(root, example),
                answer_model=FixedAnswerModel((0.4, 0.6)),
                policy_model=ScriptedPolicyModel(
                    ("I", "B")
                ),
            )

            complete = runner.run(example.sample_id)

        with self.assertRaisesRegex(
            ValueError,
            "must terminate with an answer",
        ):
            EpisodeTrajectory(
                sample_id=complete.sample_id,
                steps=(complete.steps[0],),
            )


if __name__ == "__main__":
    unittest.main()