"""
Inverse-reinforcement-learning utilities.
"""

from birl_multimodal_agents.irl.config import (
    REAL_ANSWER_UTILITY_GRID,
    REAL_INFORMATION_GAIN_GRID,
    REAL_INSPECTION_COST_GRID,
    make_real_inference_weight_grid,
)
from birl_multimodal_agents.irl.data import (
    ForcedEvidenceRecord,
    ObservedInferenceRecord,
    load_forced_evidence_records,
    load_observed_inference_records,
)
from birl_multimodal_agents.irl.evaluation import (
    LikelihoodKind,
    evaluate_observed_weights,
    fit_observed_posterior,
    split_observed_records,
    summarize_observed_records,
)
from birl_multimodal_agents.irl.features import (
    RewardFeatures,
    RewardWeights,
    answer_features,
    inspection_features,
    linear_reward,
)
from birl_multimodal_agents.irl.likelihood import (
    DemonstrationPair,
    LoggedPolicyPair,
    dataset_log_likelihood,
    demonstration_log_likelihood,
    logged_policy_dataset_log_likelihood,
    logged_policy_log_likelihood,
    mean_action_log_likelihood,
    mean_logged_policy_log_likelihood,
)
from birl_multimodal_agents.irl.planning import (
    PlannedEpisode,
    PlannedLevel,
    action_features,
    plan_episode,
)
from birl_multimodal_agents.irl.posterior import (
    GridPosterior,
    GridPosteriorPoint,
    infer_grid_posterior,
    infer_grid_posterior_from_log_likelihoods,
    infer_logged_policy_grid_posterior,
    make_weight_grid,
)
from birl_multimodal_agents.irl.schema import (
    EvidenceState,
    InferenceEpisode,
    LoggedActionDistribution,
    LoggedPolicyDemonstration,
    TrajectoryDemonstration,
)
from birl_multimodal_agents.irl.synthetic import (
    sample_demonstration,
    sample_demonstration_dataset,
)
from birl_multimodal_agents.irl.vectorized import (
    VectorizedHardLikelihood,
)

__all__ = (
    "REAL_ANSWER_UTILITY_GRID",
    "REAL_INFORMATION_GAIN_GRID",
    "REAL_INSPECTION_COST_GRID",
    "DemonstrationPair",
    "EvidenceState",
    "ForcedEvidenceRecord",
    "GridPosterior",
    "GridPosteriorPoint",
    "InferenceEpisode",
    "LikelihoodKind",
    "LoggedActionDistribution",
    "LoggedPolicyDemonstration",
    "LoggedPolicyPair",
    "ObservedInferenceRecord",
    "PlannedEpisode",
    "PlannedLevel",
    "RewardFeatures",
    "RewardWeights",
    "TrajectoryDemonstration",
    "VectorizedHardLikelihood",
    "action_features",
    "answer_features",
    "dataset_log_likelihood",
    "demonstration_log_likelihood",
    "evaluate_observed_weights",
    "fit_observed_posterior",
    "infer_grid_posterior",
    "infer_grid_posterior_from_log_likelihoods",
    "infer_logged_policy_grid_posterior",
    "inspection_features",
    "linear_reward",
    "load_forced_evidence_records",
    "load_observed_inference_records",
    "logged_policy_dataset_log_likelihood",
    "logged_policy_log_likelihood",
    "make_real_inference_weight_grid",
    "make_weight_grid",
    "mean_action_log_likelihood",
    "mean_logged_policy_log_likelihood",
    "plan_episode",
    "sample_demonstration",
    "sample_demonstration_dataset",
    "split_observed_records",
    "summarize_observed_records",
)
