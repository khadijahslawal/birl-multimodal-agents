import unittest
from pathlib import Path

from birl_multimodal_agents.data.schema import VStarExample
from birl_multimodal_agents.models.prompting import (
    choice_label,
    format_multiple_choice_prompt,
    format_sequential_action_prompt,
)


def make_example(options: tuple[str, ...]) -> VStarExample:
    return VStarExample(
        sample_id="test-example",
        category="direct_attributes",
        image_path=Path("unused.jpg"),
        target_objects=("SECRET_TARGET",),
        bboxes_xy_wh=((10.0, 20.0, 30.0, 40.0),),
        question="What color is the object?",
        options=options,
        answer_index=1,
    )


class MultipleChoicePromptTests(unittest.TestCase):
    def test_formats_four_choice_question(self) -> None:
        example = make_example(("red", "blue", "green", "yellow"))

        prompt = format_multiple_choice_prompt(example)

        expected = "\n".join(
            [
                "Use the provided image to answer the multiple-choice question.",
                "",
                "Question: What color is the object?",
                "",
                "Choices:",
                "(A) red",
                "(B) blue",
                "(C) green",
                "(D) yellow",
                "",
                "Respond with exactly one option letter and no additional text.",
                "Answer:",
            ]
        )
        self.assertEqual(prompt, expected)

    def test_supports_two_choice_question(self) -> None:
        example = make_example(("left", "right"))

        prompt = format_multiple_choice_prompt(example)

        self.assertIn("(A) left", prompt)
        self.assertIn("(B) right", prompt)
        self.assertNotIn("(C)", prompt)

    def test_does_not_leak_annotation_metadata(self) -> None:
        example = make_example(("red", "blue"))

        prompt = format_multiple_choice_prompt(example)

        self.assertNotIn("SECRET_TARGET", prompt)
        self.assertNotIn("10.0", prompt)
        self.assertNotIn("correct", prompt.lower())

    def test_rejects_non_multiple_choice_question(self) -> None:
        example = make_example(("only option",))

        with self.assertRaisesRegex(ValueError, "at least two options"):
            format_multiple_choice_prompt(example)

    def test_choice_labels(self) -> None:
        self.assertEqual(choice_label(0), "A")
        self.assertEqual(choice_label(3), "D")

        with self.assertRaisesRegex(ValueError, "between 0 and 25"):
            choice_label(26)

class SequentialActionPromptTests(unittest.TestCase):
    def test_formats_level_zero_prompt_with_inspect(self) -> None:
        example = make_example(("left", "right"))

        prompt = format_sequential_action_prompt(
            example=example,
            evidence_level=0,
            available_actions=("I", "A", "B"),
        )

        expected = "\n".join(
            [
                (
                    "Choose the next action for this sequential visual "
                    "question-answering episode."
                ),
                "Current evidence level: 0 of 2.",
                (
                    "You may inspect for more visual evidence or "
                    "answer now."
                ),
                "",
                "Question: What color is the object?",
                "",
                "Choices:",
                "(A) left",
                "(B) right",
                "",
                "Available action codes:",
                (
                    "I = INSPECT: reveal evidence Level 1 and "
                    "continue the episode."
                ),
                (
                    "A = ANSWER: choose option (A) and terminate "
                    "the episode."
                ),
                (
                    "B = ANSWER: choose option (B) and terminate "
                    "the episode."
                ),
                "",
                (
                    "Respond with exactly one available action code "
                    "and no additional text."
                ),
                "Action:",
            ]
        )

        self.assertEqual(prompt, expected)

    def test_level_one_inspect_reveals_level_two(self) -> None:
        example = make_example(("left", "right"))

        prompt = format_sequential_action_prompt(
            example=example,
            evidence_level=1,
            available_actions=("I", "A", "B"),
        )

        self.assertIn(
            (
                "I = INSPECT: reveal evidence Level 2 and "
                "continue the episode."
            ),
            prompt,
        )

    def test_level_two_requires_an_answer(self) -> None:
        example = make_example(
            ("red", "blue", "green", "yellow")
        )

        prompt = format_sequential_action_prompt(
            example=example,
            evidence_level=2,
            available_actions=("A", "B", "C", "D"),
        )

        self.assertIn(
            (
                "No further inspection is available at evidence "
                "Level 2. You must answer."
            ),
            prompt,
        )
        self.assertNotIn("I = INSPECT", prompt)

        for action in ("A", "B", "C", "D"):
            self.assertIn(
                (
                    f"{action} = ANSWER: choose option ({action}) "
                    "and terminate the episode."
                ),
                prompt,
            )

    def test_does_not_include_unavailable_answer_actions(self) -> None:
        example = make_example(("left", "right"))

        prompt = format_sequential_action_prompt(
            example=example,
            evidence_level=0,
            available_actions=("I", "A", "B"),
        )

        self.assertIn("A = ANSWER", prompt)
        self.assertIn("B = ANSWER", prompt)
        self.assertNotIn("C = ANSWER", prompt)
        self.assertNotIn("D = ANSWER", prompt)

    def test_rejects_actions_inconsistent_with_level(self) -> None:
        example = make_example(("left", "right"))

        invalid_cases = (
            (0, ("A", "B")),
            (1, ("I", "A")),
            (2, ("I", "A", "B")),
        )

        for evidence_level, actions in invalid_cases:
            with self.subTest(
                evidence_level=evidence_level,
                actions=actions,
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "available_actions is inconsistent",
                ):
                    format_sequential_action_prompt(
                        example=example,
                        evidence_level=evidence_level,
                        available_actions=actions,
                    )

    def test_does_not_leak_annotation_metadata(self) -> None:
        example = make_example(("left", "right"))

        prompt = format_sequential_action_prompt(
            example=example,
            evidence_level=0,
            available_actions=("I", "A", "B"),
        )

        self.assertNotIn("SECRET_TARGET", prompt)
        self.assertNotIn("10.0", prompt)
        self.assertNotIn("correct", prompt.lower())

if __name__ == "__main__":
    unittest.main()