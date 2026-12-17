"""Choose one of several sampled plans consistently across planning cycles.

Port of NVIDIA AlpaSim's ``CLOSEST_LATERAL`` strategy
(src/driver/src/alpasim_driver/models/trajectory_selection.py, Apache-2.0,
Copyright (c) 2026 NVIDIA Corporation), used in the Alpamayo 2 Edge closed-loop
evaluation: always taking the first sample makes the driven path jump between
modes. The previous selected plan is kept in world coordinates and compared,
in the current ego frame, by mean lateral offset over the overlapping horizon.
"""

from __future__ import annotations

import math

import numpy as np

from .ego_motion import EgoState
from .utils import ego_to_world, world_to_ego

STRATEGIES = ("closest_lateral", "first")
_STEP_US = 100_000  # Alpamayo waypoints are spaced 0.1 s apart.


class CandidateSelector:
    def __init__(self, strategy: str = "closest_lateral") -> None:
        if strategy not in STRATEGIES:
            raise ValueError(f"alpamayo.trajectory_selection must be one of {STRATEGIES}")
        self._strategy = strategy
        self._previous: tuple[np.ndarray, np.ndarray] | None = None

    def reset(self) -> None:
        self._previous = None

    def select(self, candidates: list[list[list[float]]], state: EgoState) -> int:
        """Return the index of the candidate to drive and remember it for the next cycle."""
        plans = np.asarray(candidates, dtype=float)
        times = state.timestamp_us + np.arange(1, plans.shape[1] + 1) * _STEP_US
        yaw = math.radians(state.yaw)
        index = 0
        if self._strategy == "closest_lateral" and self._previous is not None and len(plans) > 1:
            previous_times, previous_world = self._previous
            overlap = int(np.count_nonzero(times <= previous_times[-1]))
            previous = [world_to_ego(np.interp(t, previous_times, previous_world[:, 0]),
                                     np.interp(t, previous_times, previous_world[:, 1]), state.x, state.y, yaw)
                        for t in times[:overlap]]
            lateral = np.abs(plans[:, :overlap, 1] - np.asarray(previous)[:, 1])
            index = int(lateral.mean(axis=1).argmin())
        self._previous = (times, np.array([ego_to_world(x, y, state.x, state.y, yaw) for x, y in plans[index]]))
        return index
