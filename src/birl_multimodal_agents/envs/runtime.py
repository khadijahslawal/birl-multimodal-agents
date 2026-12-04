from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from birl_multimodal_agents.data.schema import EvidenceObservation, VStarExample
from birl_multimodal_agents.data.vstar import load_vstar_examples
from birl_multimodal_agents.envs.config import EvidenceConfig
from birl_multimodal_agents.envs.evidence import EvidenceProvider


@dataclass(frozen=True)
class EvidenceItem:
    """One model-ready example paired with its requested evidence level."""

    example: VStarExample
    observation: EvidenceObservation


class VStarEvidenceRuntime:
    """Load V*Bench once and generate evidence observations on demand."""

    def __init__(
        self,
        examples: Sequence[VStarExample],
        provider: EvidenceProvider,
    ) -> None:
        if not examples:
            raise ValueError("examples cannot be empty")

        examples_by_id = {example.sample_id: example for example in examples}
        if len(examples_by_id) != len(examples):
            raise ValueError("example sample IDs must be unique")

        self.examples = tuple(examples)
        self.provider = provider
        self._examples_by_id = examples_by_id

    @classmethod
    def from_paths(
        cls,
        dataset_root: Path,
        evidence_config_path: Path,
        exclusion_manifest_path: Path | None = None,
    ) -> "VStarEvidenceRuntime":
        """Construct the runtime from tracked dataset and evidence settings."""
        examples = load_vstar_examples(
            dataset_root=dataset_root,
            exclusion_manifest_path=exclusion_manifest_path,
        )
        config = EvidenceConfig.from_yaml(evidence_config_path)
        return cls(
            examples=examples,
            provider=EvidenceProvider(config=config),
        )

    def __len__(self) -> int:
        return len(self.examples)

    def get_example(self, sample_id: str) -> VStarExample:
        try:
            return self._examples_by_id[sample_id]
        except KeyError as error:
            raise KeyError(f"Unknown V*Bench sample ID: {sample_id!r}") from error

    def make_item(self, sample_id: str, level: int) -> EvidenceItem:
        example = self.get_example(sample_id)
        return EvidenceItem(
            example=example,
            observation=self.provider.make_observation(example, level),
        )

    def iter_level(self, level: int) -> Iterator[EvidenceItem]:
        """Yield the requested evidence level for every selected example."""
        if level not in (0, 1, 2):
            raise ValueError(f"Unknown evidence level: {level}")

        for example in self.examples:
            yield EvidenceItem(
                example=example,
                observation=self.provider.make_observation(example, level),
            )
