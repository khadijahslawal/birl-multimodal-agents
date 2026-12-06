from dataclasses import dataclass
from typing import Literal
from pathlib import Path

import yaml 

ModelDType = Literal["bfloat16", "float16", "float32"]
AttentionImplementation = Literal["eager", "sdpa", "flash_attention_2",]

VALID_DTYPES = {"bfloat16", "float16", "float32"}
VALID_ATTENTION_IMPLEMENTATIONS = {
    "eager",
    "sdpa",
    "flash_attention_2",
}

 
@dataclass(frozen=True)
class VisionProcessorConfig:
    min_pixels: int | None 
    max_pixels: int | None 

    def __post_init__(self) -> None:
        if self.min_pixels is not None and self.min_pixels <= 0:
            raise ValueError("min_pixels must either be posiitve or null")

        if self.max_pixels is not None and self.max_pixels <= 0:
            raise ValueError("max_pixels must either be positive or null")

        if (self.min_pixels is not None and self.max_pixels is not None and self.min_pixels > self.max_pixels):
            raise ValueError("min_pixels cannot exceed max_pixels")

@dataclass(frozen=True)
class QwenVLConfig:
    model_id: str 
    revision: str | None 
    dtype: ModelDType
    device_map: str
    attention_implementation: AttentionImplementation
    processor: VisionProcessorConfig

    def __post_init__(self) -> None:
        if not self.model_id.strip():
            raise ValueError("model_id cannot be empty")

        if self.revision is not None and not self.revision.strip():
            raise ValueError("revision must be non-empty or null")

        if self.dtype not in VALID_DTYPES:
            raise ValueError(f"Unsupported dtype: {self.dtype!r}")

        if not self.device_map.strip():
            raise ValueError("device_map cannot be empty")

        if (self.attention_implementation not in VALID_ATTENTION_IMPLEMENTATIONS):
            raise ValueError(
                "Unsupported attention implementation: "
                f"{self.attention_implementation!r}"
            )

    @classmethod
    def from_yaml(cls, path: Path) -> "QwenVLConfig":
        with path.open(encoding="utf-8") as file:
            values = yaml.safe_load(file)

        if not isinstance(values, dict):
            raise ValueError(f"{path}: expected a YAML mapping")

        processor_values = values.get("processor")

        if not isinstance(processor_values, dict):
            raise ValueError(f"{path}: processor must be a mapping")

        return cls(
            model_id=values["model_id"],
            revision=values.get("revision"),
            dtype=values["dtype"],
            device_map=values["device_map"],
            attention_implementation=values["attention_implementation"],
            processor=VisionProcessorConfig(min_pixels=processor_values.get("min_pixels"),
                                            max_pixels=processor_values.get("max_pixels"),
                                            ),
        )

