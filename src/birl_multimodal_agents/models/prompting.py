from typing import Literal

from birl_multimodal_agents.data.schema import VStarExample
from birl_multimodal_agents.trajectories.schema import (
    INSPECT_ACTION,
    ActionCode,
    answer_action_codes,
    available_action_codes,
)

ActionPromptVariant = Literal[
    "default",
    "no_level_counter",
    "unnumbered_inspect",
    "answer_first",
    "confidence",
    "stated_cost_low",
    "stated_cost_high",
]
ACTION_PROMPT_VARIANTS: tuple[ActionPromptVariant, ...] = (
    "default",
    "no_level_counter",
    "unnumbered_inspect",
    "answer_first",
    "confidence",
    "stated_cost_low",
    "stated_cost_high",
)

# Points per inspection for the stated-cost treatments. A correct answer
# always earns 10 points and an incorrect answer 0. From the forced-evidence
# baseline, inspecting at Level 0 is worth about +4.8 points of expected
# accuracy, so 1 point leaves Level 0 inspection rational and 5 points makes
# it roughly break-even.
STATED_INSPECTION_COSTS: dict[str, int] = {
    "stated_cost_low": 1,
    "stated_cost_high": 5,
}


def stated_cost_instruction(inspection_cost: int) -> str:
    unit = "point" if inspection_cost == 1 else "points"
    return (
        f"Each inspection costs {inspection_cost} {unit}. A correct answer "
        "earns 10 points, and an incorrect answer earns 0 points."
    )


def choice_label(index: int) -> str:
    """
    Checking that the label or index is a singular letter A - Z
    """
    if not 0 <= index < 26:
        raise ValueError("choice index must be between 0 and 25")

    return chr(ord("A") + index)


def format_multiple_choice_prompt(example: VStarExample) -> str:
    if len(example.options) < 2:
        raise ValueError("multiple choice questions require at least two options")

    choice_lines = [
        f"({choice_label(index)}) {option}" # (A) red
        for index, option in enumerate(example.options)
    ]

    return "\n".join(
        [
            "Use the provided image to answer the multiple-choice question.",
            "",
            f"Question: {example.question}",
            "",
            "Choices:",
            *choice_lines,
            "",
            "Respond with exactly one option letter and no additional text.",
            "Answer:",
        ]
    )

def format_sequential_action_prompt(
    example: VStarExample,
    evidence_level: int,
    available_actions: tuple[ActionCode, ...],
    variant: ActionPromptVariant = "default",
) -> str:
    """
    Format an INSPECT-versus-ANSWER policy prompt.
    """
    expected_actions = available_action_codes(
        evidence_level=evidence_level,
        number_of_choices=len(example.options),
    )

    if available_actions != expected_actions:
        raise ValueError(
            "available_actions is inconsistent with the evidence level and number of choices"
        )

    if variant not in ACTION_PROMPT_VARIANTS:
        raise ValueError(
            f"unknown action prompt variant: {variant!r}"
        )

    choice_lines = [
        f"({choice_label(index)}) {option}"
        for index, option in enumerate(example.options)
    ]

    answer_lines: list[str] = []
    for action in answer_action_codes(len(example.options)):
        answer_lines.append(
            f"{action} = ANSWER: choose option ({action}) "
            "and terminate the episode."
        )

    inspect_lines: list[str] = []
    if INSPECT_ACTION in available_actions:
        revealed_evidence = (
            "more evidence"
            if variant == "unnumbered_inspect"
            else f"evidence Level {evidence_level + 1}"
        )
        inspect_lines.append(
            f"I = INSPECT: reveal {revealed_evidence} and continue the episode."
        )
    action_lines = (
        answer_lines + inspect_lines
        if variant == "answer_first"
        else inspect_lines + answer_lines
    )

    level_instruction = (
        (
            "You may answer now or inspect for more visual evidence."
            if variant == "answer_first"
            else "You may inspect for more visual evidence or answer now."
        )
        if evidence_level < 2
        else (
            "No further inspection is available at evidence Level 2. "
            "You must answer."
        )
    )
    variant_lines: list[str] = []

    if evidence_level < 2 and variant == "confidence":
        variant_lines.append(
            "Inspect only if you are not confident in your answer "
            "from the current image."
        )
    elif evidence_level < 2 and variant in STATED_INSPECTION_COSTS:
        variant_lines.append(
            stated_cost_instruction(STATED_INSPECTION_COSTS[variant])
        )

    prompt_lines = [
        (
            "Choose the next action for this sequential visual "
            "question-answering episode."
        ),
        level_instruction,
        *variant_lines,
        "",
        f"Question: {example.question}",
        "",
        "Choices:",
        *choice_lines,
        "",
        "Available action codes:",
        *action_lines,
        "",
        (
            "Respond with exactly one available action code and "
            "no additional text."
        ),
        "Action:",
    ]
    if variant not in ("no_level_counter", "unnumbered_inspect"):
        prompt_lines.insert(
            1,
            f"Current evidence level: {evidence_level} of 2.",
        )

    return "\n".join(prompt_lines)
