from typing import Any

from birl_multimodal_agents.data.schema import (
    EvidenceObservation,
    VStarExample,
)
from birl_multimodal_agents.models.base import (
    ActionPrediction,
    ModelPrediction,
)
from birl_multimodal_agents.models.config import QwenVLConfig
from birl_multimodal_agents.models.prompting import (
    ActionPromptVariant,
    choice_label,
    format_multiple_choice_prompt,
    format_sequential_action_prompt,
)
from birl_multimodal_agents.models.scoring import (
    action_values_from_log_scores,
    prediction_from_choice_log_scores,
)
from birl_multimodal_agents.trajectories.schema import (
    ActionCode,
)


def build_qwen_messages(example: VStarExample, observation: EvidenceObservation) -> list[dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": observation.image,
                },
                {
                    "type": "text",
                    "text": format_multiple_choice_prompt(example),
                },
            ],
        }
    ]

def build_qwen_action_messages(
        example: VStarExample,
        observation: EvidenceObservation,
        available_actions: tuple[ActionCode, ...],
        action_prompt_variant: ActionPromptVariant = "default",
) -> list[dict[str, Any]]:
    """
    Build the multimodal message used for policy scoring.
    """
    return [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": observation.image,
                },
                {
                    "type": "text",
                    "text": format_sequential_action_prompt(
                        example=example,
                        evidence_level=observation.level,
                        available_actions=available_actions,
                        variant=action_prompt_variant,
                    ),
                },
            ],
        }
    ]
def single_token_choice_ids(tokenizer: Any, number_of_choices: int, ) -> tuple[int, ...]:
    """
    This converts the human-readable answer labels such as A, B, C, D into the vocabulary IDs used internally by the model.
    "A" → token ID 101
    """
    token_ids: list[int] = []

    for index in range(number_of_choices):
        label = choice_label(index)
        encoded = tokenizer.encode(
            label,
            add_special_tokens=False,
        )

        if len(encoded) != 1:
            raise ValueError(
                f"Choice label {label!r} produced {len(encoded)} tokens; "
                "single-token choice scoring is required"
            )
        token_ids.append(encoded[0])

    return tuple(token_ids)

def single_token_action_ids(
        tokenizer: Any,
        actions: tuple[ActionCode, ...],
) -> tuple[int, ...]:
    """
    Resolve each legal action code to one vocabulary token
    """
    if not actions:
        raise ValueError("actions cannot be empty")

    token_ids: list[int] = []

    for action in actions:
        encoded = tokenizer.encode(
            action,
            add_special_tokens=False,
        )

        if len(encoded) != 1:
            raise ValueError(
                f"Action code {action!r} produced "
                f"{len(encoded)} tokens; single-token action "
                "scoring is required"
            )
        token_ids.append(encoded[0])

    return tuple(token_ids)


class QwenVLModel:
    name = "qwen3_vl"
    is_oracle = False

    def __init__(self,
                 config: QwenVLConfig,
                 model: Any,
                 processor: Any,
                 torch_module: Any,
                 action_prompt_variant: ActionPromptVariant = "default",
                 ) -> None:
        self.config = config
        self.model = model
        self.processor = processor
        self.torch = torch_module
        self.action_prompt_variant = action_prompt_variant

    @classmethod
    def from_config(
        cls,
        config: QwenVLConfig,
        action_prompt_variant: ActionPromptVariant = "default",
    ) -> "QwenVLModel":
        try:
            import torch
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        except ImportError as error:
            raise RuntimeError(
                "Qwen dependencies are not installed."
                "Run `uv sync --extra qwen` on the GPU machine."
            ) from error

        dtype = getattr(torch, config.dtype)

        model_kwargs: dict[str, Any] = {
            "dtype": dtype,
            "device_map": config.device_map,
            "attn_implementation": config.attention_implementation,
        }
        processor_kwargs: dict[str, Any] = {}

        if config.revision is not None:
            model_kwargs["revision"] = config.revision
            processor_kwargs["revision"] = config.revision

        model = Qwen3VLForConditionalGeneration.from_pretrained(
            config.model_id,
            **model_kwargs
        )
        model.eval()

        processor = AutoProcessor.from_pretrained(
            config.model_id,
            **processor_kwargs
        )

        if config.processor.min_pixels is not None:
            processor.image_processor.min_pixels = (config.processor.min_pixels)

        if config.processor.max_pixels is not None:
            processor.image_processor.max_pixels = (config.processor.max_pixels)

        return cls(
            config=config,
            model=model,
            processor=processor,
            torch_module=torch,
            action_prompt_variant=action_prompt_variant,
        )


    def _next_token_log_scores(
            self,
            messages: list[dict[str, Any]],
            token_ids: tuple[int, ...],
    ) -> tuple[float, ...]:
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        inputs.pop("token_type_ids", None)
        inputs = inputs.to(self.model.device)

        with self.torch.inference_mode():
            outputs = self.model(
                **inputs,
                logits_to_keep=1,
                use_cache=False,
            )

        next_token_logits = outputs.logits[0, -1]

        return tuple(
            float(next_token_logits[token_id].item())
            for token_id in token_ids
        )


    def predict(self, example:VStarExample, observation: EvidenceObservation) -> ModelPrediction:
        messages = build_qwen_messages(example, observation)
        token_ids = single_token_choice_ids(
            tokenizer=self.processor.tokenizer,
            number_of_choices=len(example.options),
        )

        choice_log_scores = self._next_token_log_scores(
            messages=messages,
            token_ids=token_ids,
        )

        return prediction_from_choice_log_scores(
            choice_log_scores
        )

    def predict_action(
        self,
        example: VStarExample,
        observation: EvidenceObservation,
        available_actions: tuple[ActionCode, ...],
    ) -> ActionPrediction:
        messages = build_qwen_action_messages(
            example=example,
            observation=observation,
            available_actions=available_actions,
            action_prompt_variant=self.action_prompt_variant,
        )
        token_ids = single_token_action_ids(
            tokenizer=self.processor.tokenizer,
            actions=available_actions,
        )
        action_log_scores = self._next_token_log_scores(
            messages=messages,
            token_ids=token_ids,
        )
        action_values = action_values_from_log_scores(
            actions=available_actions,
            log_scores=action_log_scores,
        )

        #take the action with the maximum probability
        selected_action = max(
            action_values,
            key=lambda action_value: action_value.probability,
        ).action

        return ActionPrediction(
            action_values=action_values,
            selected_action=selected_action,
        )
