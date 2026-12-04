from dataclasses import dataclass
from pathlib import Path 
from typing import Literal

import yaml 

CropType = Literal["full", "target_union"]
Interpolation = Literal["nearest", "bilinear", "bicubic", "lanczos"]

@dataclass(frozen=True)
class LevelConfig:
    crop: CropType
    context_scale: float
    max_side: int | None 

    def __post_init__(self) -> None:
        if self.context_scale < 1.0:
            raise ValueError("context_scale must be at least 1.0")

        if self.max_side is not None and self.max_side <= 0:
            raise ValueError("max_side must be positive")

@dataclass(frozen=True)
class EvidenceConfig:
    version: str 
    level0: LevelConfig
    level1: LevelConfig
    level2: LevelConfig
    interpolation: Interpolation

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("version must not be empty")
        if self.level0.crop != "full":
            raise ValueError("Level 0 must use the full image")
        if self.level1.context_scale <= self.level2.context_scale:
            raise ValueError("Level 1 should contain more context than Level 2")

    @classmethod
    def from_yaml(cls, path: Path) -> "EvidenceConfig":
        with path.open() as file:
            values = yaml.safe_load(file)

        return cls(
            version=values["version"],
            level0=LevelConfig(**values["level0"]),
            level1=LevelConfig(**values["level1"]),
            level2=LevelConfig(**values["level2"]),
            interpolation=values["interpolation"],
        )
