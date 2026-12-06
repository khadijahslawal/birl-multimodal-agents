from birl_multimodal_agents.data.schema import VStarExample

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
