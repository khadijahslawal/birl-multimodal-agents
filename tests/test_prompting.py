import unittest
from pathlib import Path

from birl_multimodal_agents.data.schema import VStarExample
from birl_multimodal_agents.models.prompting import (
    choice_label,
    format_multiple_choice_prompt,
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


if __name__ == "__main__":
    unittest.main()