from typing import Any

from birl_multimodal_agents.models.base import ModelPrediction
from birl_multimodal_agents.data.schema import VStarExample, EvidenceObservation
from birl_multimodal_agents.models.prompting import (choice_label, format_multiple_choice_prompt)
from birl_multimodal_agents.models.scoring import prediction_from_choice_log_scores
from birl_multimodal_agents.models.config import QwenVLConfig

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

class QwenVLModel:
    name = "qwen3_vl"
    is_oracle = False 

    def __init__(self, 
                 config: QwenVLConfig,
                 model: Any,
                 processor: Any,
                 torch_module: Any,
                 ) -> None:
        self.config = config
        self.model = model 
        self.processor = processor
        self.torch = torch_module

    @classmethod
    def from_config(cls, config: QwenVLConfig) -> "QwenVLModel":
        try:
            import torch 
            from transformers import (AutoProcessor, Qwen3VLForConditionalGeneration)
        except ImportError as error:
            raise RuntimeError(
                "Qwen dependecies are not installed."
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
        )

    def predict(self, example:VStarExample, observation: EvidenceObservation) -> ModelPrediction:
        messages = build_qwen_messages(example, observation)

        inputs = self.processor.apply_chat_template(
            messages,
            tokenizer=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        
        # Qwen3-VL does not need this legacy field.
        inputs.pop("token_type_ids", None)
        inputs = inputs.to(self.model.device)

        choice_token_ids = single_token_choice_ids(
            tokenizer=self.processor.tokenizer,
            number_of_choices=len(example.options),
        )
        with self.torch.inference_mode():
            outputs = self.model(**inputs,
                                 logits_to_keep=1,
                                 use_cache=False,)

        next_token_logits = outputs.logits[0, -1]
        choice_log_scores = tuple(
            float(next_token_logits[token_id].item())
            for token_id in choice_token_ids
        )

        return prediction_from_choice_log_scores(
            choice_log_scores
        )
