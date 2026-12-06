import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from birl_multimodal_agents.envs.runtime import VStarEvidenceRuntime
from birl_multimodal_agents.models.base import EvidenceModel
from birl_multimodal_agents.models.baselines import make_baseline
from birl_multimodal_agents.models.config import QwenVLConfig
from birl_multimodal_agents.models.qwen3_vl import QwenVLModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run forced-level baselines on the filtered V*Bench runtime."
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/vstar_bench"),
    )
    parser.add_argument(
        "--evidence-config",
        type=Path,
        default=Path("configs/evidence/vstar_v1.yaml"),
    )
    parser.add_argument(
        "--exclusion-manifest",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--backend",
        choices=("random", "oracle", "qwen3_vl"),
        default="random",
        help="Prediction backend. Oracle is only a scoring smoke test; "
             "qwen3_vl loads the configured vision-language model.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path("configs/models/qwen3_vl_4b.yaml"),
        help="Model configuration used by learned VLM backends.",
    )
    parser.add_argument(
        "--levels",
        type=int,
        nargs="+",
        choices=(0, 1, 2),
        default=(0, 1, 2),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optionally evaluate only the first N filtered examples.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/baselines"),
    )
    return parser.parse_args()


def make_evidence_model(
    backend: str,
    seed: int,
    model_config_path: Path,
) -> EvidenceModel:
    if backend in {"random", "oracle"}:
        return make_baseline(backend, seed=seed)

    if backend == "qwen3_vl":
        config = QwenVLConfig.from_yaml(model_config_path)
        return QwenVLModel.from_config(config)

    raise ValueError(f"Unsupported backend: {backend!r}")


def level_selection_name(levels: Sequence[int]) -> str:
    if not levels:
        raise ValueError("levels cannot be empty")
    return "levels_" + "-".join(str(level) for level in levels)


def normalized_entropy(probabilities: Sequence[float]) -> float:
    if len(probabilities) <= 1:
        return 0.0
    entropy = -sum(
        probability * math.log(probability)
        for probability in probabilities
        if probability > 0.0
    )
    return entropy / math.log(len(probabilities))


def prediction_margin(probabilities: Sequence[float]) -> float:
    ordered = sorted(probabilities, reverse=True)
    return ordered[0] - ordered[1] if len(ordered) > 1 else ordered[0]


def summarize_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def metrics(subset: Sequence[dict[str, Any]]) -> dict[str, float | int]:
        return {
            "count": len(subset),
            "accuracy": (
                sum(record["prediction"]["correct"] for record in subset)
                / len(subset)
                if subset
                else 0.0
            ),
        }

    levels = sorted({record["evidence"]["level"] for record in records})
    categories = sorted({record["category"] for record in records})
    return {
        "overall": metrics(records),
        "by_level": {
            str(level): metrics(
                [record for record in records if record["evidence"]["level"] == level]
            )
            for level in levels
        },
        "by_category": {
            category: metrics(
                [record for record in records if record["category"] == category]
            )
            for category in categories
        },
        "by_level_and_category": {
            str(level): {
                category: metrics(
                    [
                        record
                        for record in records
                        if record["evidence"]["level"] == level
                        and record["category"] == category
                    ]
                )
                for category in categories
            }
            for level in levels
        },
    }


def evaluate_baseline(
    runtime: VStarEvidenceRuntime,
    baseline: EvidenceModel,
    levels: Sequence[int],
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not levels or any(level not in (0, 1, 2) for level in levels):
        raise ValueError("levels must contain one or more of 0, 1, and 2")
    if len(set(levels)) != len(levels):
        raise ValueError("levels cannot contain duplicates")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive or omitted")

    selected_examples = runtime.examples[:limit]
    records: list[dict[str, Any]] = []
    for level in levels:
        for example in selected_examples:
            item = runtime.make_item(example.sample_id, level)
            model_prediction = baseline.predict(example, item.observation)
            if len(model_prediction.probabilities) != len(example.options):
                raise ValueError(
                    f"{baseline.name} returned {len(model_prediction.probabilities)} "
                    f"probabilities for {len(example.options)} options"
                )

            probabilities = model_prediction.probabilities
            predicted_index = model_prediction.predicted_index
            records.append(
                {
                    "sample_id": example.sample_id,
                    "category": example.category,
                    "source_image": str(example.image_path),
                    "question": example.question,
                    "options": list(example.options),
                    "answer": {
                        "index": example.answer_index,
                        "label": chr(ord("A") + example.answer_index),
                        "text": example.options[example.answer_index],
                    },
                    "evidence": {
                        "level": level,
                        "crop_xyxy": list(item.observation.crop_xyxy),
                        "output_size": list(item.observation.image.size),
                        "original_size": list(item.observation.original_size),
                        "transform_version": item.observation.transform_version,
                    },
                    "prediction": {
                        "backend": baseline.name,
                        "index": predicted_index,
                        "label": chr(ord("A") + predicted_index),
                        "text": example.options[predicted_index],
                        "probabilities": list(probabilities),
                        "top_probability": max(probabilities),
                        "margin": prediction_margin(probabilities),
                        "normalized_entropy": normalized_entropy(probabilities),
                        "raw_response": model_prediction.raw_response,
                        "correct": predicted_index == example.answer_index,
                    },
                }
            )

    return records, summarize_records(records)


def write_results(
    records: Sequence[dict[str, Any]],
    summary: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    summary_path = output_dir / "summary.json"
    predictions_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    return predictions_path, summary_path


def main() -> None:
    args = parse_args()

    model = make_evidence_model(
        backend=args.backend,
        seed=args.seed,
        model_config_path=args.model_config,
    )
    runtime = VStarEvidenceRuntime.from_paths(
        dataset_root=args.dataset_root,
        evidence_config_path=args.evidence_config,
        exclusion_manifest_path=args.exclusion_manifest,
    )
    records, metrics = evaluate_baseline(
        runtime=runtime,
        baseline=model,
        levels=args.levels,
        limit=args.limit,
    )

    selection_name = (
        args.exclusion_manifest.stem
        if args.exclusion_manifest is not None
        else "full_dataset"
    )
    limit_name = f"limit_{args.limit}" if args.limit is not None else "all"
    levels_name = level_selection_name(args.levels)
    run_dir = (
        args.output_dir
        / model.name
        / runtime.provider.config.version
        / selection_name
        / levels_name
        / f"seed_{args.seed}_{limit_name}"
    )
    summary = {
        "run": {
            "backend": model.name,
            "oracle_smoke_test": model.is_oracle,
            "seed": args.seed,
            "levels": list(args.levels),
            "available_examples": len(runtime),
            "evaluated_examples": len(runtime.examples[: args.limit]),
            "dataset_root": str(args.dataset_root.resolve()),
            "evidence_config": str(args.evidence_config.resolve()),
            "evidence_version": runtime.provider.config.version,
            "exclusion_manifest": (
                str(args.exclusion_manifest.resolve())
                if args.exclusion_manifest is not None
                else None
            ),
            "model_config": (
                str(args.model_config.resolve())
                if args.backend == "qwen3_vl"
                else None
            ),
            "model_id": getattr(
                getattr(model, "config", None),
                "model_id",
                None,
            ),
            "model_revision": getattr(
                getattr(model, "config", None),
                "revision",
                None,
            ),
        },
        "metrics": metrics,
    }
    predictions_path, summary_path = write_results(
        records=records,
        summary=summary,
        output_dir=run_dir,
    )

    print(f"Backend: {model.name}")
    if model.is_oracle:
        print("Warning: oracle is a scoring smoke test, not a scientific baseline.")
    print(f"Available examples: {len(runtime)}")
    print(f"Evaluated predictions: {len(records)}")
    print(f"Overall accuracy: {metrics['overall']['accuracy']:.3f}")
    print(f"Predictions: {predictions_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
