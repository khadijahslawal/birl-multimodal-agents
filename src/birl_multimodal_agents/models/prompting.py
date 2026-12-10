from birl_multimodal_agents.data.schema import VStarExample
from birl_multimodal_agents.trajectories.schema import (
    ActionCode,
    INSPECT_ACTION,
    answer_action_codes,
    available_action_codes,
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

def format_sequential_action_prompt(example: VStarExample,
                                    evidence_level: int,
                                    available_actions: tuple[ActionCode, ...],) -> str:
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

    choice_lines = [
        f"({choice_label(index)}) {option}"
        for index, option in enumerate(example.options)
    ]

    action_lines : list[str] = []

    if INSPECT_ACTION in available_actions:
        action_lines.append(
            "I = INSPECT: reveal evidence "
            f"Level {evidence_level + 1} and continue the episode."
        )

    for action in answer_action_codes(len(example.options)):
        action_lines.append(
            f"{action} = ANSWER: choose option ({action}) "
            "and terminate the episode."
        )

    level_instruction = (
        "You may inspect for more visual evidence or answer now."
        if evidence_level < 2
        else (
            "No further inspection is available at evidence Level 2. "
            "You must answer."
        )
    )

    return "\n".join(
        [
            (
                "Choose the next action for this sequential visual "
                "question-answering episode."
            ),
            f"Current evidence level: {evidence_level} of 2.",
            level_instruction,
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
    )