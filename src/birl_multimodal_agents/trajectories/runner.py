from birl_multimodal_agents.envs.sequential import (
    SequentialEvidenceEnvironment,
)
from birl_multimodal_agents.models.base import (
    EvidenceModel,
    SequentialPolicyModel,
)
from birl_multimodal_agents.models.scoring import (
    answer_uncertainty_from_prediction,
)
from birl_multimodal_agents.trajectories.schema import (
    EpisodeTrajectory,
    TrajectoryStep,
)


class SequentialEpisodeRunner:
    """Run one complete INSPECT-versus-ANSWER episode."""

    def __init__(
        self,
        environment: SequentialEvidenceEnvironment,
        answer_model: EvidenceModel,
        policy_model: SequentialPolicyModel,
    ) -> None:
        self.environment = environment
        self.answer_model = answer_model
        self.policy_model = policy_model

    def run(self, sample_id: str) -> EpisodeTrajectory:
        state = self.environment.reset(sample_id)
        steps: list[TrajectoryStep] = []

        while True:
            answer_prediction = self.answer_model.predict(
                example=state.example,
                observation=state.observation,
            )

            if (
                len(answer_prediction.probabilities)
                != len(state.example.options)
            ):
                raise ValueError(
                    f"{self.answer_model.name} returned "
                    f"{len(answer_prediction.probabilities)} answer "
                    f"probabilities for "
                    f"{len(state.example.options)} choices"
                )

            answer_uncertainty = (
                answer_uncertainty_from_prediction(
                    answer_prediction
                )
            )

            action_prediction = self.policy_model.predict_action(
                example=state.example,
                observation=state.observation,
                available_actions=state.available_actions,
            )

            result = self.environment.step(
                state=state,
                action=action_prediction.selected_action,
            )

            steps.append(
                TrajectoryStep(
                    sample_id=state.sample_id,
                    evidence_level=state.evidence_level,
                    available_actions=state.available_actions,
                    answer_uncertainty=answer_uncertainty,
                    action_values=(
                        action_prediction.action_values
                    ),
                    selected_action=(
                        action_prediction.selected_action
                    ),
                    terminal_correctness=(
                        result.terminal_correctness
                    ),
                )
            )

            if result.terminated:
                return EpisodeTrajectory(
                    sample_id=sample_id,
                    steps=tuple(steps),
                )

            next_state = result.next_state
            if next_state is None:
                raise RuntimeError(
                    "nonterminal transition did not produce a state"
                )

            state = next_state