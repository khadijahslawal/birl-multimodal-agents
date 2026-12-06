import unittest
from pathlib import Path

from PIL import Image

from birl_multimodal_agents.data.schema import (
    EvidenceObservation,
    VStarExample,
)
from birl_multimodal_agents.models.prompting import (
    format_multiple_choice_prompt,
)
from birl_multimodal_agents.models.qwen3_vl import (
    build_qwen_messages,
    single_token_choice_ids,
    QwenVLModel
)

from unittest.mock import MagicMock

class FakeTokenizer:
    token_ids = {
        "A": 101,
        "B": 102,
        "C": 103,
        "D": 104,
    }

    def encode(
        self,
        text: str,
        add_special_tokens: bool,
    ) -> list[int]:
        self.last_add_special_tokens = add_special_tokens
        return [self.token_ids[text]]


class MultiTokenTokenizer:
    def encode(
        self,
        text: str,
        add_special_tokens: bool,
    ) -> list[int]:
        return [10, 11]


def make_example() -> VStarExample:
    return VStarExample(
        sample_id="test-example",
        category="direct_attributes",
        image_path=Path("unused.jpg"),
        target_objects=("object",),
        bboxes_xy_wh=((10.0, 20.0, 30.0, 40.0),),
        question="What color is the object?",
        options=("red", "blue", "green", "yellow"),
        answer_index=1,
    )


def make_observation() -> EvidenceObservation:
    return EvidenceObservation(
        sample_id="test-example",
        level=1,
        image=Image.new("RGB", (100, 80)),
        crop_xyxy=(10, 20, 110, 100),
        original_size=(500, 400),
        transform_version="test-evidence-v1",
    )


class QwenVLTests(unittest.TestCase):
    def test_builds_image_and_text_message(self) -> None:
        example = make_example()
        observation = make_observation()

        messages = build_qwen_messages(
            example,
            observation,
        )

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        self.assertIs(
            messages[0]["content"][0]["image"],
            observation.image,
        )
        self.assertEqual(
            messages[0]["content"][1]["text"],
            format_multiple_choice_prompt(example),
        )

    def test_predict_requests_tokenized_processor_output(self) -> None:
        processor = MagicMock()
        processor.apply_chat_template.side_effect = RuntimeError(
            "stop after chat template"
        )

        backend = QwenVLModel(
            config=MagicMock(),
            model=MagicMock(),
            processor=processor,
            torch_module=MagicMock(),
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "stop after chat template",
        ):
            backend.predict(
                make_example(),
                make_observation(),
            )

        call_kwargs = processor.apply_chat_template.call_args.kwargs
        self.assertTrue(call_kwargs["tokenize"])
        self.assertNotIn("tokenizer", call_kwargs)

    def test_resolves_single_token_choice_ids(self) -> None:
        tokenizer = FakeTokenizer()

        token_ids = single_token_choice_ids(
            tokenizer=tokenizer,
            number_of_choices=4,
        )

        self.assertEqual(token_ids, (101, 102, 103, 104))
        self.assertFalse(tokenizer.last_add_special_tokens)

    def test_rejects_multi_token_choice_labels(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "single-token choice scoring is required",
        ):
            single_token_choice_ids(
                tokenizer=MultiTokenTokenizer(),
                number_of_choices=2,
            )


if __name__ == "__main__":
    unittest.main()