"""Lane-graph routes and the turn-by-turn text Alpamayo Edge and 1.5 condition on.

``route_to_nav_text`` is copied from NVIDIA AlpaSim
(src/utils/alpasim_utils/nav_text.py, Apache-2.0, Copyright (c) 2026 NVIDIA
Corporation). Its wording is the wording the models were trained on.
"""

from __future__ import annotations

import logging
import math
import random
from typing import Any

import numpy as np

from .ego_motion import EgoState
from .utils import world_to_ego

logger = logging.getLogger(__name__)

# --- Begin AlpaSim nav_text.py (Apache-2.0) ---------------------------------
# Shortest segment that still defines a bearing.  Resampled routes can repeat
# their last waypoint as padding.
_MIN_SEGMENT_LENGTH_M = 1e-3


def route_to_nav_text(
    route_in_rig: np.ndarray,
    *,
    min_lookahead_m: float = 5.0,
    turn_angle_deg: float = 30.0,
    distance_lookahead_m: float = 40.0,
) -> str | None:
    """Classify the route ahead as a left turn, a right turn, or straight.

    Args:
        route_in_rig: Route waypoints of shape ``(N, 3)`` in the rig frame at
            t0 (+x forward, +y left).  Rows may be NaN, which is how a
            partially known route is padded.
        min_lookahead_m: Turns detected nearer than this are ignored; the ego is
            already in them and the training labels start a few metres out.
        turn_angle_deg: Heading change that separates a turn from lane
            curvature.
        distance_lookahead_m: Turns detected beyond this are ignored; they are
            outside the trained label range and get reported on a later cycle as
            the ego approaches.

    Returns:
        ``"Turn left in {N}m"``, ``"Turn right in {N}m"`` or
        ``"Continue straight"``, or None if the route holds no usable waypoint,
        in which case the model runs unconditioned.
    """
    if route_in_rig.size == 0:
        return None

    xy = route_in_rig[:, :2]
    points = xy[~np.isnan(xy).any(axis=1)]
    if len(points) == 0:
        return None

    if len(points) >= 2:
        keep = np.ones(len(points), dtype=bool)
        keep[1:] = (
            np.linalg.norm(np.diff(points, axis=0), axis=1) > _MIN_SEGMENT_LENGTH_M
        )
        points = points[keep]

    # Measuring a heading change needs two segments.  With one segment the route
    # is indistinguishable from a straight road at an angle to the ego, or from
    # a parallel lane offset.
    if len(points) < 3:
        return "Continue straight"

    distances = np.linalg.norm(points, axis=1)

    # Take the initial road heading as the chord across the near zone rather
    # than the first segment alone, so that a constant yaw offset between ego
    # and road does not read as a turn.
    near = np.flatnonzero(distances <= min_lookahead_m)
    start, end = (near[0], near[-1]) if len(near) >= 2 else (0, 1)
    base = points[end] - points[start]
    if np.linalg.norm(base) < _MIN_SEGMENT_LENGTH_M:
        base = points[1] - points[0]
    initial_heading = np.arctan2(base[1], base[0])

    # Segment k runs points[k] -> points[k + 1].  The turn is attributed to the
    # far endpoint, where the heading change has been realised, which is also
    # the distance to report.
    segments = np.diff(points, axis=0)
    headings = np.arctan2(segments[:, 1], segments[:, 0])
    deviations = np.remainder(headings - initial_heading + np.pi, 2 * np.pi) - np.pi
    endpoint_distances = distances[1:]

    turning = (
        (endpoint_distances >= min_lookahead_m)
        & (endpoint_distances <= distance_lookahead_m)
        & (np.abs(deviations) > np.radians(turn_angle_deg))
    )
    if not turning.any():
        return "Continue straight"

    index = int(np.argmax(turning))
    direction = "left" if deviations[index] > 0 else "right"
    return f"Turn {direction} in {max(1, round(endpoint_distances[index]))}m"
# --- End AlpaSim nav_text.py ------------------------------------------------

_LOOKAHEAD_M = 80.0  # AlpaSim sends 80 m of route ahead of the ego.
_SEARCH_AHEAD_M = 30.0  # Progress search window; prevents snapping to a later, crossing route section.


class RouteNavigator:
    """Plan a random route over CARLA's lane graph and describe the road ahead.

    The route follows the current lane; each junction branch is chosen with
    a seeded random generator. Leaving the route by more than
    ``max_deviation_m`` replans from the nearest lane and counts a replan.
    """

    def __init__(self, carla_map: Any, *, length_m: float = 1000.0, spacing_m: float = 2.0,
                 seed: int | None = None, max_deviation_m: float = 8.0) -> None:
        self._map = carla_map
        self.length_m = length_m
        self._spacing = spacing_m
        self._random = random.Random(seed)
        self._max_deviation = max_deviation_m
        self.replans = 0
        self._completed_m = 0.0

    def plan(self, location: Any) -> None:
        waypoint = self._map.get_waypoint(location)
        self.route_xy = [(waypoint.transform.location.x, waypoint.transform.location.y)]
        self._cumulative = [0.0]
        self._last = waypoint
        self._index = 0
        self._extend()

    def _extend(self) -> None:
        """Keep at least the lookahead plus the remaining target length planned."""
        needed = self._cumulative[self._index] + max(_LOOKAHEAD_M, self.length_m - self._completed_m) + _LOOKAHEAD_M
        while self._cumulative[-1] < needed:
            choices = self._last.next(self._spacing)
            if not choices:
                break  # Dead end: the route ends here.
            self._last = self._random.choice(choices)
            location = self._last.transform.location
            self._cumulative.append(self._cumulative[-1] + math.dist(self.route_xy[-1], (location.x, location.y)))
            self.route_xy.append((location.x, location.y))

    @property
    def completion(self) -> float:
        return min(1.0, (self._completed_m + self._cumulative[self._index]) / self.length_m)

    def update(self, state: EgoState) -> str | None:
        """Advance along the route and return the navigation text for this pose."""
        end = int(np.searchsorted(self._cumulative, self._cumulative[self._index] + _SEARCH_AHEAD_M, "right"))
        window = np.asarray(self.route_xy[self._index:end])
        offsets = np.hypot(window[:, 0] - state.x, window[:, 1] - state.y)
        if offsets.min() > self._max_deviation:
            import carla

            logger.warning("Left the planned route by %.1f m; replanning", offsets.min())
            self._completed_m += self._cumulative[self._index]
            self.replans += 1
            # The new route starts at the nearest lane, even when the ego is still off the road.
            self.plan(carla.Location(x=state.x, y=state.y, z=state.z))
        else:
            self._index += int(offsets.argmin())
            self._extend()
        end = int(np.searchsorted(self._cumulative, self._cumulative[self._index] + _LOOKAHEAD_M, "right"))
        yaw = math.radians(state.yaw)
        ahead = np.array([(*world_to_ego(x, y, state.x, state.y, yaw), 0.0) for x, y in self.route_xy[self._index:end]])
        return route_to_nav_text(ahead)
