from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from birl_multimodal_agents.data.schema import VStarExample
from birl_multimodal_agents.envs.runtime import (VStarEvidenceRuntime)
from birl_multimodal_agents.trajectories.runner import (SequentialEpisodeRunner)
from birl_multimodal_agents.trajectories.schema import (EpisodeTrajectory)

@dataclass(frozen=True)
class CollectedRollout:
    """
    One dataset paired with its completed trajectory
    """

    example: VStarExample
    trajectory: EpisodeTrajectory

    def __post_init__(self) -> None:
        if self.example.sample_id != self.trajectory.sample_id:
            raise ValueError(
                "example and trajectory sample IDs must match"
            )

    @property
    def sample_id(self) -> str:
        return self.example.sample_id


class SequentialRolloutCollector:
    """
    Collect sequential trajectories in deterministic dataset order.
    """

    def __init__(
            self,
            runtime: VStarEvidenceRuntime,
            runner: SequentialEpisodeRunner,
    ) -> None:
        self.runtime = runtime
        self.runner = runner


    def iter_rollouts(
            self,
            sample_ids: Sequence[str] | None = None,
            limit: int | None = None,
    ) -> Iterator[CollectedRollout]:
        """
        Yield completed rollouts without retaining the full run.
        """
        examples = self._select_examples(
            sample_ids=sample_ids,
            limit=limit
        )

        return (
            self._collect_example(example)
            for example in examples
        )

    def collect(
            self,
            sample_ids: Sequence[str] | None = None,
            limit: int | None = None,
    ) -> tuple[CollectedRollout, ...]:
        """
        Collect selected rollouts into an immutable tuple.
        """
        return tuple(
            self.iter_rollouts(
                sample_ids=sample_ids,
                limit=limit,
            )
        )

    def _select_examples(
            self,
            sample_ids: Sequence[str] | None,
            limit: int | None,
    ) -> tuple[VStarExample, ...]:
        if limit is not None and limit <= 0:
            raise ValueError("limit must be positive or omitted")

        if sample_ids is None:
            examples = self.runtime.examples
        else:
            requested_ids = tuple(sample_ids)

            if not requested_ids:
                raise ValueError("sample_ids cannot be empty")

            if len(set(requested_ids)) != len(requested_ids):
                raise ValueError(
                    "sample_ids cannot contain duplicates"
                )
            examples = tuple(
                self.runtime.get_example(sample_id)
                for sample_id in requested_ids
            )

        if limit is not None:
            return tuple(examples[:limit])

        return tuple(examples)

    def _collect_example(
            self,
            example: VStarExample
    ) -> CollectedRollout:
        trajectory = self.runner.run(example.sample_id)

        return CollectedRollout(
            example=example,
            trajectory=trajectory,
        )
