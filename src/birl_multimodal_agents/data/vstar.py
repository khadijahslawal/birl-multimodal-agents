from dataclasses import dataclass
from pathlib import Path
from typing import Literal
import PIL
import re
import json

from birl_multimodal_agents.data.schema import VStarExample, bbox_xy_wh


CHOICE_PATTERN = re.compile(r"^\(([A-Z])\)\s+(.+)$")
VALID_CATEGORIES = {"direct_attributes", "relative_position"}


def parse_manifest_text(text: str) -> tuple[str, tuple[str, ...]]:
    """
    test_questions.jsonl stores the right evaluation option order and correct label.
    For example, sa_10052 has “pink” first in its annotation, while the evaluation manifest places it at choice C.

    "text": (
        "What is the pose of the woman with yellow backpack?\n"
        "(A) walking\n"
        "(B) running\n"
        "(C) squatting\n"
        "(D) standing\n"
        "Answer with the option's letter from the given choices directly."
    )

    returns
    question
    # "What is the pose of the woman with yellow backpack?"

    options
    # ("walking", "running", "squatting", "standing")
    """
    lines = text.splitlines()

    question = lines[0]

    choice_lines = lines[1:-1]

    options = tuple(
        choice_line[4:] for choice_line in choice_lines
    )

    return question, options

def label_to_index(label: str) -> int:
    """
    Returns the index of the answer label
    """
    label = label.strip().upper()

    if len(label) != 1 or not label.isalpha():
        raise ValueError(f"Invalid answer label : {label!r}")

    return ord(label) - ord("A")

def load_vstar_examples(dataset_root: Path) -> list[VStarExample]:
    """
    Read the V*bench image and annotation files
    """
    manifest_path = dataset_root / "test_questions.jsonl"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing question manifest: {manifest_path}"
        )

    # Read paired JSON and image files here.
    # Convert each annotation into a Vstart Example.

    examples: list[VStarExample] = []

    with manifest_path.open(encoding="utf-8") as manifest:
        for line_number, line in enumerate(manifest, start=1):
            if not line.strip():
                continue

            record = json.loads(line)

            category = record["category"]
            if category not in VALID_CATEGORIES:
                raise ValueError(
                    f"Invalid category on line {line_number}: "
                    f"{category!r}"
                )

            image_relative_path = Path(record["image"])
            image_path = dataset_root / image_relative_path
            annotation_path = image_path.with_suffix(".json")

            if not image_path.exists():
                raise FileNotFoundError(
                    f"Missing image: {image_path}"
                )

            if not annotation_path.exists():
                raise FileNotFoundError(
                    f"Missing annotation: {annotation_path}"
                )

            with annotation_path.open(encoding="utf-8") as file:
                annotation = json.load(file)

            target_objects = tuple(annotation["target_object"])

            bboxes_xy_wh = tuple(
                (float(x), float(y), float(width), float(height))
                for x, y, width, height in annotation["bbox"]
            )

            if len(target_objects) != len(bboxes_xy_wh):
                raise ValueError(
                    f"{annotation_path}: found "
                    f"{len(target_objects)} target objects but "
                    f"{len(bboxes_xy_wh)} bounding boxes"
                )

            question, options = parse_manifest_text(record["text"])
            answer_index = label_to_index(record["label"])

            if not 0 <= answer_index < len(options):
                raise ValueError(
                    f"Answer index {answer_index} is invalid for "
                    f"{len(options)} options"
                    )

            sample_id = image_relative_path.with_suffix("").as_posix()

            vstar_example = VStarExample(
                    sample_id=sample_id,
                    category=category,
                    image_path=image_path,
                    target_objects=target_objects,
                    bboxes_xy_wh=bboxes_xy_wh,
                    question=question,
                    options=options,
                    answer_index=answer_index,
            )

            examples.append(vstar_example)

    if len(examples) != 191:
        raise ValueError(
            f"Expected 191 V*Bench examples, found {len(examples)}"
        )

    return examples
