import unittest
from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image

from birl_multimodal_agents.data.schema import (
    EvidenceObservation,
    VStarExample,
)
from birl_multimodal_agents.models.prompting import (
    format_multiple_choice_prompt,
    format_sequential_action_prompt,
)
from birl_multimodal_agents.models.qwen3_vl import (
    QwenVLModel,
    build_qwen_action_messages,
    build_qwen_messages,
    single_token_action_ids,
    single_token_choice_ids,
)


class FakeTokenizer:
    token_ids = {
        "I": 100,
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
        processor.tokenizer = FakeTokenizer()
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
    def test_builds_sequential_action_message(self) -> None:
        example = make_example()
        observation = make_observation()
        actions = ("I", "A", "B", "C", "D")

        messages = build_qwen_action_messages(
            example=example,
            observation=observation,
            available_actions=actions,
            action_prompt_variant="answer_first",
        )

        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        self.assertIs(
            messages[0]["content"][0]["image"],
            observation.image,
        )
        self.assertEqual(
            messages[0]["content"][1]["text"],
            format_sequential_action_prompt(
                example=example,
                evidence_level=observation.level,
                available_actions=actions,
                variant="answer_first",
            ),
        )

    def test_resolves_single_token_action_ids(self) -> None:
        tokenizer = FakeTokenizer()

        token_ids = single_token_action_ids(
            tokenizer=tokenizer,
            actions=("I", "A", "B"),
        )

        self.assertEqual(token_ids, (100, 101, 102))
        self.assertFalse(tokenizer.last_add_special_tokens)

    def test_rejects_multi_token_action_codes(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "single-token action scoring is required",
        ):
            single_token_action_ids(
                tokenizer=MultiTokenTokenizer(),
                actions=("I", "A", "B"),
            )

    def test_predict_action_scores_only_available_actions(
        self,
    ) -> None:
        processor = MagicMock()
        processor.tokenizer = FakeTokenizer()

        backend = QwenVLModel(
            config=MagicMock(),
            model=MagicMock(),
            processor=processor,
            torch_module=MagicMock(),
            action_prompt_variant="confidence",
        )
        backend._next_token_log_scores = MagicMock(
            return_value=(3.0, 1.0, 2.0, 0.0, -1.0)
        )

        prediction = backend.predict_action(
            example=make_example(),
            observation=make_observation(),
            available_actions=("I", "A", "B", "C", "D"),
        )

        self.assertEqual(
            tuple(
                action_value.action
                for action_value in prediction.action_values
            ),
            ("I", "A", "B", "C", "D"),
        )
        self.assertAlmostEqual(
            sum(
                action_value.probability
                for action_value in prediction.action_values
            ),
            1.0,
        )
        self.assertEqual(prediction.selected_action, "I")

        call_kwargs = (
            backend._next_token_log_scores.call_args.kwargs
        )
        self.assertEqual(
            call_kwargs["token_ids"],
            (100, 101, 102, 103, 104),
        )
        action_prompt = call_kwargs["messages"][0][
            "content"
        ][1]["text"]
        self.assertIn(
            "Inspect only if you are not confident",
            action_prompt,
        )

    def test_level_two_action_prediction_excludes_inspect(
        self,
    ) -> None:
        processor = MagicMock()
        processor.tokenizer = FakeTokenizer()

        backend = QwenVLModel(
            config=MagicMock(),
            model=MagicMock(),
            processor=processor,
            torch_module=MagicMock(),
        )
        backend._next_token_log_scores = MagicMock(
            return_value=(0.0, 1.0, 3.0, 2.0)
        )

        observation = make_observation()
        observation = EvidenceObservation(
            sample_id=observation.sample_id,
            level=2,
            image=observation.image,
            crop_xyxy=observation.crop_xyxy,
            original_size=observation.original_size,
            transform_version=observation.transform_version,
        )

        prediction = backend.predict_action(
            example=make_example(),
            observation=observation,
            available_actions=("A", "B", "C", "D"),
        )

        self.assertEqual(
            tuple(
                action_value.action
                for action_value in prediction.action_values
            ),
            ("A", "B", "C", "D"),
        )
        self.assertEqual(prediction.selected_action, "C")

        call_kwargs = (
            backend._next_token_log_scores.call_args.kwargs
        )
        self.assertEqual(
            call_kwargs["token_ids"],
            (101, 102, 103, 104),
        )


if __name__ == "__main__":
    unittest.main()
