import argparse
import json
import random
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageDraw, ImageFont

from birl_multimodal_agents.data.schema import EvidenceObservation, VStarExample
from birl_multimodal_agents.data.vstar import load_vstar_examples
from birl_multimodal_agents.envs.config import EvidenceConfig
from birl_multimodal_agents.envs.evidence import EvidenceProvider

CATEGORIES = ("direct_attributes", "relative_position")
HEADER_HEIGHT = 56
ROW_HEIGHT = 330
INFO_WIDTH = 330
IMAGE_CELL_WIDTH = 360
IMAGE_AREA_HEIGHT = 260


@dataclass(frozen=True)
class PreviewRecord:
    example: VStarExample
    observations: tuple[EvidenceObservation, ...]
    metadata: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate balanced V*Bench evidence validation previews."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/evidence/vstar_v1.yaml"),
        help="Path to the evidence configuration to preview.",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/vstar_bench"),
        help="Path to the downloaded V*Bench dataset.",
    )
    parser.add_argument(
        "--exclusion-manifest",
        type=Path,
        default=None,
        help="Optional JSON manifest of sample IDs to exclude.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/previews/evidence_validation"),
        help="Root directory for versioned validation artifacts.",
    )
    parser.add_argument(
        "--samples-per-category",
        type=int,
        default=4,
        help="Number of examples to sample from each task category.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for deterministic balanced sampling.",
    )
    return parser.parse_args()


def sample_examples_by_category(
    examples: Sequence[VStarExample],
    samples_per_category: int,
    seed: int,
) -> list[VStarExample]:
    """Return a deterministic, balanced sample from both task categories."""
    if samples_per_category <= 0:
        raise ValueError("samples_per_category must be positive")

    random_generator = random.Random(seed)
    selected: list[VStarExample] = []

    for category in CATEGORIES:
        candidates = sorted(
            (example for example in examples if example.category == category),
            key=lambda example: example.sample_id,
        )
        if len(candidates) < samples_per_category:
            raise ValueError(
                f"Requested {samples_per_category} {category!r} examples, "
                f"but only {len(candidates)} are available"
            )

        guaranteed_examples: list[VStarExample] = []
        if category == "relative_position":
            one_target_examples = [
                example for example in candidates if len(example.bboxes_xy_wh) == 1
            ]
            two_target_examples = [
                example for example in candidates if len(example.bboxes_xy_wh) == 2
            ]
            if samples_per_category == 1 and two_target_examples:
                guaranteed_examples.append(random_generator.choice(two_target_examples))
            elif samples_per_category >= 2:
                if one_target_examples:
                    guaranteed_examples.append(random_generator.choice(one_target_examples))
                if two_target_examples:
                    guaranteed_examples.append(random_generator.choice(two_target_examples))

        guaranteed_ids = {example.sample_id for example in guaranteed_examples}
        remaining_candidates = [
            example for example in candidates if example.sample_id not in guaranteed_ids
        ]
        remaining_count = samples_per_category - len(guaranteed_examples)
        selected.extend(guaranteed_examples)
        selected.extend(random_generator.sample(remaining_candidates, remaining_count))

    return selected


def crop_contains_bbox(
    crop_xyxy: tuple[int, int, int, int],
    bbox_xy_wh: tuple[float, float, float, float],
) -> bool:
    crop_x1, crop_y1, crop_x2, crop_y2 = crop_xyxy
    target_x, target_y, target_width, target_height = bbox_xy_wh
    return (
        crop_x1 <= target_x
        and crop_y1 <= target_y
        and crop_x2 >= target_x + target_width
        and crop_y2 >= target_y + target_height
    )


def crop_contains_crop(
    outer_xyxy: tuple[int, int, int, int],
    inner_xyxy: tuple[int, int, int, int],
) -> bool:
    outer_x1, outer_y1, outer_x2, outer_y2 = outer_xyxy
    inner_x1, inner_y1, inner_x2, inner_y2 = inner_xyxy
    return (
        outer_x1 <= inner_x1
        and outer_y1 <= inner_y1
        and outer_x2 >= inner_x2
        and outer_y2 >= inner_y2
    )


def observation_metadata(
    observation: EvidenceObservation,
    target_boxes: tuple[tuple[float, float, float, float], ...],
) -> dict[str, Any]:
    return {
        "crop_xyxy": list(observation.crop_xyxy),
        "output_size": list(observation.image.size),
        "original_size": list(observation.original_size),
        "transform_version": observation.transform_version,
        "all_targets_visible": all(
            crop_contains_bbox(observation.crop_xyxy, target_box)
            for target_box in target_boxes
        ),
    }


def make_preview_record(
    provider: EvidenceProvider,
    example: VStarExample,
) -> PreviewRecord:
    observations = tuple(
        provider.make_observation(example=example, level=level)
        for level in range(3)
    )
    level_metadata = {
        str(observation.level): observation_metadata(
            observation,
            example.bboxes_xy_wh,
        )
        for observation in observations
    }
    level1_crop = observations[1].crop_xyxy
    level2_crop = observations[2].crop_xyxy
    relative_position_targets_visible = (
        example.category != "relative_position"
        or (
            level_metadata["1"]["all_targets_visible"]
            and level_metadata["2"]["all_targets_visible"]
        )
    )
    checks = {
        "all_targets_visible_at_every_level": all(
            metadata["all_targets_visible"]
            for metadata in level_metadata.values()
        ),
        "relative_position_targets_visible": relative_position_targets_visible,
        "level2_contained_within_level1": crop_contains_crop(
            level1_crop,
            level2_crop,
        ),
    }
    correct_answer_label = chr(ord("A") + example.answer_index)
    metadata = {
        "sample_id": example.sample_id,
        "category": example.category,
        "image_path": str(example.image_path),
        "target_objects": list(example.target_objects),
        "annotated_target_count": len(example.bboxes_xy_wh),
        "target_bboxes_xy_wh": [list(box) for box in example.bboxes_xy_wh],
        "question": example.question,
        "options": list(example.options),
        "correct_answer": {
            "index": example.answer_index,
            "label": correct_answer_label,
            "text": example.options[example.answer_index],
        },
        "levels": level_metadata,
        "automated_checks": checks,
        "manual_reference_object_review_required": (
            example.category == "relative_position"
            and len(example.bboxes_xy_wh) < 2
        ),
    }
    return PreviewRecord(
        example=example,
        observations=observations,
        metadata=metadata,
    )


def load_font(
    size: int,
    bold: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(font_name, size=size)
    except OSError:
        return ImageFont.load_default()


def render_contact_sheet(records: Sequence[PreviewRecord], output_path: Path) -> None:
    """Render raw evidence observations with compact identifying labels."""
    if not records:
        raise ValueError("At least one preview record is required")

    canvas_width = INFO_WIDTH + 3 * IMAGE_CELL_WIDTH
    canvas_height = HEADER_HEIGHT + len(records) * ROW_HEIGHT
    canvas = Image.new("RGB", (canvas_width, canvas_height), "white")
    draw = ImageDraw.Draw(canvas)
    header_font = load_font(20, bold=True)
    body_font = load_font(15)
    body_bold_font = load_font(15, bold=True)
    label_font = load_font(13)

    draw.rectangle((0, 0, canvas_width, HEADER_HEIGHT), fill="#18324a")
    draw.text((14, 15), "Example", font=header_font, fill="white")
    for level in range(3):
        column_x = INFO_WIDTH + level * IMAGE_CELL_WIDTH
        draw.text(
            (column_x + 12, 15),
            f"Level {level}",
            font=header_font,
            fill="white",
        )

    for row_index, record in enumerate(records):
        row_y = HEADER_HEIGHT + row_index * ROW_HEIGHT
        row_fill = "#f4f7f9" if row_index % 2 == 0 else "#e8eef2"
        draw.rectangle(
            (0, row_y, canvas_width, row_y + ROW_HEIGHT),
            fill=row_fill,
        )
        draw.line(
            (0, row_y, canvas_width, row_y),
            fill="#b6c2ca",
            width=1,
        )

        answer = record.metadata["correct_answer"]
        information_lines = [
            record.example.sample_id,
            record.example.category,
            f"Targets: {', '.join(record.example.target_objects)}",
            f"Answer: {answer['label']} - {answer['text']}",
            f"Question: {record.example.question}",
        ]
        wrapped_lines: list[str] = []
        for line in information_lines:
            wrapped_lines.extend(textwrap.wrap(line, width=40) or [""])
        draw.multiline_text(
            (12, row_y + 14),
            "\n".join(wrapped_lines[:13]),
            font=body_font,
            fill="#16232c",
            spacing=5,
        )
        checks_passed = all(record.metadata["automated_checks"].values())
        draw.text(
            (12, row_y + ROW_HEIGHT - 28),
            f"Automated checks: {'passed' if checks_passed else 'failed'}",
            font=body_bold_font,
            fill="#146c43" if checks_passed else "#b42318",
        )
        if record.metadata["manual_reference_object_review_required"]:
            draw.text(
                (12, row_y + ROW_HEIGHT - 50),
                "Manual review: unannotated reference",
                font=body_bold_font,
                fill="#9a6700",
            )

        for observation in record.observations:
            column_x = INFO_WIDTH + observation.level * IMAGE_CELL_WIDTH
            image_area_y = row_y + 8
            maximum_width = IMAGE_CELL_WIDTH - 20
            maximum_height = IMAGE_AREA_HEIGHT - 16
            display_scale = min(
                maximum_width / observation.image.width,
                maximum_height / observation.image.height,
            )
            display_size = (
                max(1, round(observation.image.width * display_scale)),
                max(1, round(observation.image.height * display_scale)),
            )
            thumbnail = observation.image.resize(
                display_size,
                Image.Resampling.LANCZOS,
            )
            image_x = column_x + (IMAGE_CELL_WIDTH - thumbnail.width) // 2
            image_y = image_area_y + (IMAGE_AREA_HEIGHT - thumbnail.height) // 2
            canvas.paste(thumbnail, (image_x, image_y))

            label = (
                f"crop={observation.crop_xyxy}  "
                f"out={observation.image.width}x{observation.image.height}"
            )
            draw.text(
                (column_x + 10, row_y + IMAGE_AREA_HEIGHT + 18),
                label,
                font=label_font,
                fill="#16232c",
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, quality=92)


def generate_preview_validation(
    examples: Sequence[VStarExample],
    config: EvidenceConfig,
    config_path: Path,
    output_root: Path,
    samples_per_category: int,
    seed: int,
    exclusion_manifest_path: Path | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    selected_examples = sample_examples_by_category(
        examples,
        samples_per_category=samples_per_category,
        seed=seed,
    )
    provider = EvidenceProvider(config=config)
    records = [
        make_preview_record(provider, example)
        for example in selected_examples
    ]
    failures = [
        {
            "sample_id": record.example.sample_id,
            "failed_checks": [
                check_name
                for check_name, passed in record.metadata["automated_checks"].items()
                if not passed
            ],
        }
        for record in records
        if not all(record.metadata["automated_checks"].values())
    ]
    manual_review_samples = [
        record.example.sample_id
        for record in records
        if record.metadata["manual_reference_object_review_required"]
    ]
    category_counts = {
        category: sum(
            record.example.category == category
            for record in records
        )
        for category in CATEGORIES
    }
    metadata: dict[str, Any] = {
        "dataset_selection": {
            "available_examples": len(examples),
            "exclusion_manifest": (
                str(exclusion_manifest_path.resolve())
                if exclusion_manifest_path is not None
                else None
            ),
        },
        "evidence_config": {
            "path": str(config_path.resolve()),
            "version": config.version,
            "interpolation": config.interpolation,
            "level0": asdict(config.level0),
            "level1": asdict(config.level1),
            "level2": asdict(config.level2),
        },
        "sampling": {
            "seed": seed,
            "samples_per_category": samples_per_category,
            "category_counts": category_counts,
        },
        "automated_validation": {
            "passed": not failures,
            "failures": failures,
        },
        "manual_validation": {
            "status": "pending" if manual_review_samples else "ready",
            "unannotated_reference_object_samples": manual_review_samples,
        },
        "manual_review_checklist": [
            "Level 0 retains the full scene while limiting fine target detail.",
            "Level 1 adds useful evidence without making every example trivial.",
            "Level 2 makes answer-relevant evidence legible.",
            "All annotated targets are visible in relative-position examples.",
            "For one-target relative-position annotations, the unannotated reference object named in the question remains visible.",
            "Level 2 is visually consistent with the Level 1 region.",
        ],
        "examples": [record.metadata for record in records],
    }

    selection_name = (
        exclusion_manifest_path.stem
        if exclusion_manifest_path is not None
        else "full_dataset"
    )
    versioned_output_dir = output_root / config.version / selection_name
    contact_sheet_path = versioned_output_dir / "contact_sheet.jpg"
    metadata_path = versioned_output_dir / "metadata.json"
    render_contact_sheet(records, contact_sheet_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return contact_sheet_path, metadata_path, metadata


def main() -> None:
    args = parse_args()
    config = EvidenceConfig.from_yaml(args.config)
    examples = load_vstar_examples(
        args.dataset_root,
        exclusion_manifest_path=args.exclusion_manifest,
    )
    contact_sheet_path, metadata_path, metadata = generate_preview_validation(
        examples=examples,
        config=config,
        config_path=args.config,
        output_root=args.output_dir,
        samples_per_category=args.samples_per_category,
        seed=args.seed,
        exclusion_manifest_path=args.exclusion_manifest,
    )

    print(f"Available examples: {len(examples)}")
    print(f"Contact sheet: {contact_sheet_path}")
    print(f"Metadata: {metadata_path}")
    print(
        "Automated validation: "
        f"{'passed' if metadata['automated_validation']['passed'] else 'failed'}"
    )
    manual_validation = metadata["manual_validation"]
    print(f"Manual validation: {manual_validation['status']}")
    if manual_validation["unannotated_reference_object_samples"]:
        print(
            "Review unannotated reference objects: "
            + ", ".join(
                manual_validation["unannotated_reference_object_samples"]
            )
        )
    if not metadata["automated_validation"]["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
