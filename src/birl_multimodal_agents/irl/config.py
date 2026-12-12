from birl_multimodal_agents.irl.features import (
    RewardWeights,
)
from birl_multimodal_agents.irl.posterior import (
    make_weight_grid,
)

REAL_INFORMATION_GAIN_GRID = tuple(
    float(value) for value in range(21)
)
REAL_INSPECTION_COST_GRID = (
    -2.0,
    -1.5,
    -1.0,
    -0.5,
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
)
REAL_ANSWER_UTILITY_GRID = tuple(
    float(value) for value in range(11)
)


def make_real_inference_weight_grid() -> tuple[
    RewardWeights, ...
]:
    """
    Return the shared grid for real fitting and recovery studies.
    """
    return make_weight_grid(
        information_gain_values=(
            REAL_INFORMATION_GAIN_GRID
        ),
        inspection_cost_values=(REAL_INSPECTION_COST_GRID),
        answer_utility_values=(REAL_ANSWER_UTILITY_GRID),
    )
