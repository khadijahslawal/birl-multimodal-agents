from pathlib import Path 

from birl_multimodal_agents.data.vstar import load_vstar_examples
from birl_multimodal_agents.envs.config import EvidenceConfig
from birl_multimodal_agents.envs.evidence import EvidenceProvider


def main() -> None:
    dataset_root = Path('data/raw/vstar_bench')

    config = EvidenceConfig.from_yaml(
        Path("configs/evidence/vstar_v1.yaml")
    )

    examples = load_vstar_examples(dataset_root)
    provider = EvidenceProvider(config=config)

    example = examples[0]

    for level in range(3):
        observation = provider.make_observation(
            example=example,
            level=level,
        )

        output_path = Path(
         f"outputs/previews/{example.sample_id}_level{level}.jpg"
        )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        observation.image.save(output_path)

if __name__ == "__main__":
    main()
