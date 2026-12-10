from typing import Literal
from dataclasses import dataclass
import math

ActionCode = Literal["I", "A", "B", "C", "D"]

INSPECT_ACTION: ActionCode = "I"
ANSWER_ACTION_CODES: tuple[ActionCode, ...] = ("A", "B", "C", "D")
ALL_ACTION_CODES: tuple[ActionCode, ...] = (INSPECT_ACTION, *ANSWER_ACTION_CODES)

def answer_action_codes(number_of_choices: int) -> tuple[ActionCode, ...]:
    """
    Return the answer actions associated with a question's choice
    """
    if not 2 <= number_of_choices <= len(ANSWER_ACTION_CODES):
        raise ValueError("Number of answer choices must be between 2 and 4")
    return ANSWER_ACTION_CODES[:number_of_choices]

def available_action_codes(evidence_level: int, 
                          number_of_choices: int,) -> tuple[ActionCode, ...]:
    """
    Return the actions available at an evidence level
    """
    if evidence_level not in (0, 1, 2):
        raise ValueError("evidence_level must be 0, 1, or 2")

    answer_actions = answer_action_codes(number_of_choices)

    if evidence_level < 2:
        return (INSPECT_ACTION, *answer_actions)

    return answer_actions

@dataclass(frozen=True)
class AnswerUncertainty:
    """
    Answer choice predictions and its derived uncertainty
    """
    predicted_index: int 
    probabilities: tuple[float, ...]
    top_probability: float 
    margin: float
    normalized_entropy: float 
    raw_response: str

    def __post_init__(self) -> None:
        if not self.probabilities:
            raise ValueError("probabilities cannot be empty")

        if any (not math.isfinite(probability) for probability in self.probabilities):
            raise ValueError("probabilities must contain only finite values")

        if any (probability < 0.0 for probability in self.probabilities):
            raise ValueError("probabilities cannot be negative")

        if not math.isclose(sum(self.probabilities), 1.0, abs_tol=1e-9,):
            raise ValueError("probabilities must sum to 1")

        if not 0 <= self.predicted_index < len(self.probabilities):
            raise ValueError("predicted_index is outside the probability vector")

        expected_top_probability = max(self.probabilities)
        if not math.isclose(self.top_probability, expected_top_probability, abs_tol=1e-9,):
            raise ValueError("top_probability must equal the largest probability")

        if not math.isclose(self.probabilities[self.predicted_index], expected_top_probability, abs_tol=1e-9,):
            raise ValueError("predicted_index must identify a largest probability")

        if not math.isfinite(self.margin):
            raise ValueError("margin must be finite")

        ordered_probabilities = sorted(self.probabilities, reverse=True,)

        expected_margin = (ordered_probabilities[0] - ordered_probabilities[1] 
                           if len(ordered_probabilities) > 1 else ordered_probabilities[0])
        if not math.isclose(self.margin, expected_margin, abs_tol=1e-9):
            raise ValueError("margin must equal the difference between the two largest probabilities")

        if not math.isfinite(self.normalized_entropy):
            raise ValueError("normalized_entropy must be finite")

        if len(self.probabilities) == 1:
            expected_entropy = 0.0
        else:
            entropy = -sum(probability * math.log(probability)
                           for probability in self.probabilities 
                           if probability > 0.0)
            expected_entropy = entropy / math.log(len(self.probabilities))

        if not math.isclose(self.normalized_entropy, expected_entropy,abs_tol=1e-9,):
            raise ValueError("normalized_entropy is inconsistent with probabilities")

        if not self.raw_response.strip():
            raise ValueError("raw_response cannot be empty")

@dataclass(frozen=True)
class ActionValue:
    """
    One legal action and its unnormalized and normalized policy values.
    """

    action: ActionCode
    score: float 
    probability: float 

    def __post_init__(self) -> None:
        if self.action not in ALL_ACTION_CODES:
            raise ValueError(f"Unknown action code: {self.action!r}")

        if not math.isfinite(self.score):
            raise ValueError("action score must be finite")

        if not math.isfinite(self.probability):
            raise ValueError("action probability must be finite")

        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("action probability must be between 0 and 1")


@dataclass(frozen=True)
class TrajectoryStep:
    """
    Complete model decision record at one evidence level.
    """
    sample_id: str
    evidence_level: int 
    available_actions: tuple[ActionCode, ...]
    answer_uncertainty: AnswerUncertainty
    action_values: tuple[ActionValue, ...]
    selected_action: ActionCode
    terminal_correctness: bool | None 

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty")

        if self.evidence_level not in (0, 1, 2):
            raise ValueError("evidence_level must be 0, 1 or 2")

        if not self.available_actions:
            raise ValueError("available_actions cannot be empty")

        if len(set(self.available_actions)) != len(self.available_actions):
            raise ValueError("available_actions cannot contain duplicates")

        if any(action not in ALL_ACTION_CODES for action in self.available_actions):
            raise ValueError("available_actions contain an unknown action code")

        answer_actions = tuple(
            action
            for action in self.available_actions
            if action != INSPECT_ACTION
        )

        if not 2 <= len(answer_actions) <= 4:
            raise ValueError("available_actions must contain between 2 and 4 answer actions")

        expected_actions = available_action_codes(
            evidence_level=self.evidence_level,
            number_of_choices=len(answer_actions),
        )             

        if self.available_actions != expected_actions:
            raise ValueError("available_actions is inconsistent with the evidence level and number of choices")    

        if len(self.answer_uncertainty.probabilities) != len(
            answer_actions
        ):
            raise ValueError(
                "answer probability count must match the number of "
                "answer actions"
            )

        if not self.action_values:
            raise ValueError("action_values cannot be empty")

        recorded_actions = tuple(
            action_value.action
            for action_value in self.action_values
        )
        if recorded_actions != self.available_actions:
            raise ValueError(
                "action_values must match available_actions in order"
            )

        if not math.isclose(
            sum(
                action_value.probability
                for action_value in self.action_values
            ),
            1.0,
            abs_tol=1e-9,
        ):
            raise ValueError("action probabilities must sum to one")

        if self.selected_action not in self.available_actions:
            raise ValueError("selected_action must be available")

        if self.selected_action == INSPECT_ACTION:
            if self.terminal_correctness is not None:
                raise ValueError(
                    "INSPECT cannot have terminal correctness"
                )
        elif not isinstance(self.terminal_correctness, bool):
            raise ValueError(
                "answer actions must have terminal correctness"
            )   

@dataclass(frozen=True)
class EpisodeTrajectory:
    """
    A completed sequential episode ending in an answer.
    """
    sample_id: str
    steps: tuple[TrajectoryStep, ...]

    def __post_init__(self) -> None:
        if not self.sample_id.strip():
            raise ValueError("sample_id cannot be empty")

        if not self.steps:
            raise ValueError("steps cannot be empty")

        if any(
            step.sample_id != self.sample_id
            for step in self.steps
        ):
            raise ValueError(
                "every trajectory step must match the episode sample ID"
            )

        expected_level = 0
        final_index = len(self.steps) - 1

        for index, step in enumerate(self.steps):
                if step.evidence_level != expected_level:
                    raise ValueError(
                        "trajectory evidence levels are not sequential"
                    )

                if step.selected_action == INSPECT_ACTION:
                    if index == final_index:
                        raise ValueError(
                            "a complete trajectory must terminate with an answer"
                        )
                    expected_level += 1
                elif index != final_index:
                    raise ValueError(
                        "an answer action must be the final trajectory step"
                    )
        if self.steps[-1].selected_action == INSPECT_ACTION:
            raise ValueError(
                "a complete trajectory must terminate with an answer"
            )

    @property
    def terminal_step(self) -> TrajectoryStep:
        return self.steps[-1]

    @property
    def terminal_correctness(self) -> bool:
        correctness = self.terminal_step.terminal_correctness

        if correctness is None:
            raise RuntimeError(
                "complete trajectory has no terminal correctness"
            )

        return correctness

    @property
    def inspection_count(self) -> int:
        return sum(
            step.selected_action == INSPECT_ACTION
            for step in self.steps
        )