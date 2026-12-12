import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from birl_multimodal_agents.envs.runtime import (
    VStarEvidenceRuntime,
)
from birl_multimodal_agents.envs.sequential import (
    SequentialEvidenceEnvironment,
)
from birl_multimodal_agents.models.config import QwenVLConfig
from birl_multimodal_agents.models.prompting import (
    ACTION_PROMPT_VARIANTS,
    ActionPromptVariant,
)
from birl_multimodal_agents.models.qwen3_vl import QwenVLModel
from birl_multimodal_agents.trajectories.collector import (
    SequentialRolloutCollector,
)
from birl_multimodal_agents.trajectories.runner import (
    SequentialEpisodeRunner,
)
from birl_multimodal_agents.trajectories.serialization import (
    ROLLOUT_SCHEMA_VERSION,
    write_rollouts_jsonl,
)


def parse_args(
    argv: Sequence[str] | None = None,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect sequential INSPECT-versus-ANSWER "
            "trajectories on filtered V*Bench."
        )
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/vstar_bench"),
    )
    parser.add_argument(
        "--evidence-config",
        type=Path,
        default=Path(
            "configs/evidence/vstar_v1.yaml"
        ),
    )
    parser.add_argument(
        "--exclusion-manifest",
        type=Path,
        default=Path(
            "configs/data/vstar_missing_reference_bbox.json"
        ),
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path(
            "configs/models/qwen3_vl_4b.yaml"
        ),
    )
    parser.add_argument(
        "--action-prompt-variant",
        choices=ACTION_PROMPT_VARIANTS,
        default="default",
        help=(
            "Sequential action prompt treatment. The forced-answer "
            "prompt is unchanged."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Optionally collect only the first N filtered "
            "examples."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/trajectories"),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Append only missing selected examples to an "
            "existing rollout file."
        ),
    )
    return parser.parse_args(argv)


def selected_sample_ids(
    runtime: VStarEvidenceRuntime,
    limit: int | None,
) -> tuple[str, ...]:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive or omitted")

    examples = (
        runtime.examples
        if limit is None
        else runtime.examples[:limit]
    )
    return tuple(
        example.sample_id
        for example in examples
    )


def load_rollout_records(
    path: Path,
) -> list[dict[str, Any]]:
    """Read and validate an existing rollout JSONL file."""
    if not path.exists():
        return []

    records: list[dict[str, Any]] = []
    seen_sample_ids: set[str] = set()

    with path.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(
            input_file,
            start=1,
        ):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON"
                ) from error

            if (
                record.get("schema_version")
                != ROLLOUT_SCHEMA_VERSION
            ):
                raise ValueError(
                    f"{path}:{line_number}: unsupported "
                    "rollout schema version"
                )

            sample_id = record.get("sample_id")
            if not isinstance(sample_id, str) or not sample_id:
                raise ValueError(
                    f"{path}:{line_number}: missing sample_id"
                )

            if sample_id in seen_sample_ids:
                raise ValueError(
                    f"{path}:{line_number}: duplicate "
                    f"sample_id {sample_id!r}"
                )

            seen_sample_ids.add(sample_id)
            records.append(record)

    return records


def remaining_sample_ids(
    selected_ids: Sequence[str],
    existing_records: Sequence[dict[str, Any]],
) -> tuple[str, ...]:
    """Return selected examples not already present."""
    selected = tuple(selected_ids)
    selected_set = set(selected)

    if len(selected_set) != len(selected):
        raise ValueError(
            "selected sample IDs cannot contain duplicates"
        )

    existing_ids = {
        record["sample_id"]
        for record in existing_records
    }

    unexpected_ids = existing_ids - selected_set
    if unexpected_ids:
        unexpected = sorted(unexpected_ids)[0]
        raise ValueError(
            "existing rollout is incompatible with the "
            f"current selection: {unexpected!r}"
        )

    return tuple(
        sample_id
        for sample_id in selected
        if sample_id not in existing_ids
    )


def summarize_rollout_records(
    records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Summarize accuracy and inspection depth."""
    def metrics(
        subset: Sequence[dict[str, Any]],
    ) -> dict[str, int | float]:
        count = len(subset)

        if count == 0:
            return {
                "count": 0,
                "accuracy": 0.0,
                "mean_inspections": 0.0,
            }

        return {
            "count": count,
            "accuracy": (
                sum(
                    bool(
                        record["trajectory"]["correct"]
                    )
                    for record in subset
                )
                / count
            ),
            "mean_inspections": (
                sum(
                    int(
                        record["trajectory"][
                            "inspection_count"
                        ]
                    )
                    for record in subset
                )
                / count
            ),
        }

    terminal_levels = sorted(
        {
            int(
                record["trajectory"][
                    "terminal_evidence_level"
                ]
            )
            for record in records
        }
    )
    inspection_counts = sorted(
        {
            int(
                record["trajectory"][
                    "inspection_count"
                ]
            )
            for record in records
        }
    )
    categories = sorted(
        {
            str(record["category"])
            for record in records
        }
    )

    return {
        "overall": metrics(records),
        "by_terminal_evidence_level": {
            str(level): metrics(
                [
                    record
                    for record in records
                    if (
                        record["trajectory"][
                            "terminal_evidence_level"
                        ]
                        == level
                    )
                ]
            )
            for level in terminal_levels
        },
        "by_inspection_count": {
            str(count): metrics(
                [
                    record
                    for record in records
                    if (
                        record["trajectory"][
                            "inspection_count"
                        ]
                        == count
                    )
                ]
            )
            for count in inspection_counts
        },
        "by_category": {
            category: metrics(
                [
                    record
                    for record in records
                    if record["category"] == category
                ]
            )
            for category in categories
        },
    }


def make_run_directory(
    output_dir: Path,
    evidence_version: str,
    exclusion_manifest: Path | None,
    action_prompt_variant: ActionPromptVariant,
    limit: int | None,
) -> Path:
    selection_name = (
        exclusion_manifest.stem
        if exclusion_manifest is not None
        else "full_dataset"
    )
    limit_name = (
        f"limit_{limit}"
        if limit is not None
        else "all"
    )

    return (
        output_dir
        / "qwen3_vl"
        / evidence_version
        / selection_name
        / "greedy"
        / action_prompt_variant
        / limit_name
    )


def run(
    args: argparse.Namespace,
) -> tuple[Path, Path, dict[str, Any]]:
    runtime = VStarEvidenceRuntime.from_paths(
        dataset_root=args.dataset_root,
        evidence_config_path=args.evidence_config,
        exclusion_manifest_path=(
            args.exclusion_manifest
        ),
    )

    selected_ids = selected_sample_ids(
        runtime=runtime,
        limit=args.limit,
    )

    run_dir = make_run_directory(
        output_dir=args.output_dir,
        evidence_version=(
            runtime.provider.config.version
        ),
        exclusion_manifest=args.exclusion_manifest,
        action_prompt_variant=args.action_prompt_variant,
        limit=args.limit,
    )
    rollout_path = run_dir / "rollouts.jsonl"
    summary_path = run_dir / "summary.json"

    existing_records = (
        load_rollout_records(rollout_path)
        if args.resume
        else []
    )
    remaining_ids = remaining_sample_ids(
        selected_ids=selected_ids,
        existing_records=existing_records,
    )

    newly_written = 0

    if remaining_ids:
        model_config = QwenVLConfig.from_yaml(
            args.model_config
        )
        model = QwenVLModel.from_config(
            model_config,
            action_prompt_variant=(
                args.action_prompt_variant
            ),
        )

        environment = SequentialEvidenceEnvironment(
            runtime
        )
        runner = SequentialEpisodeRunner(
            environment=environment,
            answer_model=model,
            policy_model=model,
        )
        collector = SequentialRolloutCollector(
            runtime=runtime,
            runner=runner,
        )

        newly_written = write_rollouts_jsonl(
            rollouts=collector.iter_rollouts(
                sample_ids=remaining_ids
            ),
            output_path=rollout_path,
            append=(
                args.resume and rollout_path.exists()
            ),
        )

    elif not args.resume:
        # A non-resume run always replaces prior output.
        write_rollouts_jsonl(
            rollouts=(),
            output_path=rollout_path,
        )

    records = load_rollout_records(rollout_path)
    metrics = summarize_rollout_records(records)

    summary: dict[str, Any] = {
        "run": {
            "backend": "qwen3_vl",
            "policy": "greedy_single_token",
            "action_prompt_variant": (
                args.action_prompt_variant
            ),
            "schema_version": (
                ROLLOUT_SCHEMA_VERSION
            ),
            "available_examples": len(runtime),
            "selected_examples": len(selected_ids),
            "previously_completed": len(
                existing_records
            ),
            "newly_completed": newly_written,
            "total_completed": len(records),
            "dataset_root": str(
                args.dataset_root.resolve()
            ),
            "evidence_config": str(
                args.evidence_config.resolve()
            ),
            "evidence_version": (
                runtime.provider.config.version
            ),
            "exclusion_manifest": str(
                args.exclusion_manifest.resolve()
            ),
            "model_config": str(
                args.model_config.resolve()
            ),
            "resume": bool(args.resume),
        },
        "metrics": metrics,
    }

    run_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return rollout_path, summary_path, summary


def main() -> None:
    args = parse_args()
    rollout_path, summary_path, summary = run(args)

    overall = summary["metrics"]["overall"]

    print(f"Wrote rollouts to: {rollout_path}")
    print(f"Wrote summary to: {summary_path}")
    print(
        "Completed "
        f"{overall['count']} episodes with "
        f"accuracy {overall['accuracy']:.4f} and "
        f"mean inspections "
        f"{overall['mean_inspections']:.4f}."
    )


if __name__ == "__main__":
    main()
