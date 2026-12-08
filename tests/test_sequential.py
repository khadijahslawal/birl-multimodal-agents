import unittest
from dataclasses import replace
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
from birl_multimodal_agents.envs.sequential import (
    SequentialEvidenceEnvironment,
    SequentialState,
)
from birl_multimodal_agents.trajectories.schema import (
    ANSWER_ACTION_CODES,
)


def make_example(
    root: Path,
    sample_id: str = "example-1",
    options: tuple[str, ...] = ("left", "right"),
    answer_index: int = 0,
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
        options=options,
        answer_index=answer_index,
    )


def make_runtime(
    root: Path,
    example: VStarExample,
) -> VStarEvidenceRuntime:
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
        examples=(example,),
        provider=EvidenceProvider(config),
    )


class SequentialEvidenceEnvironmentTests(unittest.TestCase):
    def test_reset_starts_at_level_zero(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(root)
            environment = SequentialEvidenceEnvironment(
                make_runtime(root, example)
            )

            state = environment.reset(example.sample_id)

        self.assertEqual(state.sample_id, example.sample_id)
        self.assertEqual(state.evidence_level, 0)
        self.assertEqual(
            state.available_actions,
            ("I", "A", "B"),
        )
        self.assertEqual(
            state.observation.transform_version,
            "test-evidence-v1",
        )

    def test_inspect_advances_one_level_at_a_time(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(root)
            environment = SequentialEvidenceEnvironment(
                make_runtime(root, example)
            )

            level_zero = environment.reset(example.sample_id)
            first_result = environment.step(
                level_zero,
                "I",
            )

            self.assertFalse(first_result.terminated)
            self.assertIsNone(first_result.answer_index)
            self.assertIsNone(first_result.terminal_correctness)

            level_one = first_result.next_state
            self.assertIsNotNone(level_one)
            assert level_one is not None

            self.assertEqual(level_one.evidence_level, 1)
            self.assertEqual(
                level_one.available_actions,
                ("I", "A", "B"),
            )

            second_result = environment.step(
                level_one,
                "I",
            )

            level_two = second_result.next_state
            self.assertIsNotNone(level_two)
            assert level_two is not None

        self.assertEqual(level_two.evidence_level, 2)
        self.assertEqual(
            level_two.available_actions,
            ("A", "B"),
        )
        self.assertNotIn("I", level_two.available_actions)

    def test_correct_answer_terminates_at_every_level(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(
                root,
                answer_index=1,
            )
            environment = SequentialEvidenceEnvironment(
                make_runtime(root, example)
            )

            state = environment.reset(example.sample_id)

            for expected_level in (0, 1, 2):
                with self.subTest(evidence_level=expected_level):
                    result = environment.step(
                        state,
                        ANSWER_ACTION_CODES[
                            example.answer_index
                        ],
                    )

                    self.assertTrue(result.terminated)
                    self.assertIsNone(result.next_state)
                    self.assertEqual(result.answer_index, 1)
                    self.assertTrue(
                        result.terminal_correctness
                    )

                if expected_level < 2:
                    inspect_result = environment.step(
                        state,
                        "I",
                    )
                    state = inspect_result.next_state
                    assert state is not None

    def test_incorrect_answer_terminates_as_incorrect(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(
                root,
                answer_index=0,
            )
            environment = SequentialEvidenceEnvironment(
                make_runtime(root, example)
            )
            state = environment.reset(example.sample_id)

            result = environment.step(state, "B")

        self.assertTrue(result.terminated)
        self.assertEqual(result.answer_index, 1)
        self.assertFalse(result.terminal_correctness)

    def test_rejects_answer_outside_question_choices(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(
                root,
                options=("left", "right"),
            )
            environment = SequentialEvidenceEnvironment(
                make_runtime(root, example)
            )
            state = environment.reset(example.sample_id)

            with self.assertRaisesRegex(
                ValueError,
                "unavailable",
            ):
                environment.step(state, "D")

    def test_rejects_inspect_at_level_two(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(root)
            environment = SequentialEvidenceEnvironment(
                make_runtime(root, example)
            )

            state = environment.reset(example.sample_id)

            for _ in range(2):
                result = environment.step(state, "I")
                state = result.next_state
                assert state is not None

            with self.assertRaisesRegex(
                ValueError,
                "unavailable",
            ):
                environment.step(state, "I")

    def test_four_choice_question_exposes_all_answers(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(
                root,
                options=("red", "blue", "green", "yellow"),
                answer_index=2,
            )
            environment = SequentialEvidenceEnvironment(
                make_runtime(root, example)
            )

            level_zero = environment.reset(example.sample_id)
            level_one_result = environment.step(
                level_zero,
                "I",
            )
            level_one = level_one_result.next_state
            assert level_one is not None

            level_two_result = environment.step(
                level_one,
                "I",
            )
            level_two = level_two_result.next_state
            assert level_two is not None

        self.assertEqual(
            level_zero.available_actions,
            ("I", "A", "B", "C", "D"),
        )
        self.assertEqual(
            level_two.available_actions,
            ("A", "B", "C", "D"),
        )

    def test_state_rejects_mismatched_sample_ids(self) -> None:
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            example = make_example(root)
            environment = SequentialEvidenceEnvironment(
                make_runtime(root, example)
            )
            valid_state = environment.reset(example.sample_id)

            mismatched_observation = replace(
                valid_state.observation,
                sample_id="different-example",
            )

            with self.assertRaisesRegex(
                ValueError,
                "sample IDs must match",
            ):
                SequentialState(
                    example=valid_state.example,
                    observation=mismatched_observation,
                    available_actions=(
                        valid_state.available_actions
                    ),
                )


if __name__ == "__main__":
    unittest.main()