"""Closed-loop driving metrics modelled on the CARLA Leaderboard 2.1 scoring.

The driving score is route completion times the infraction penalty
``1 / (1 + sum(coefficient * count))``. Red-light running is approximated from the vehicle's
traffic-light trigger volume: leaving it forward while the light is red.
"""

from __future__ import annotations

import math

from .ego_motion import EgoState

PENALTIES = {"pedestrian": 1.0, "vehicle": 0.70, "static": 0.60, "red_light": 0.40}
_COLLISION_DEBOUNCE_FRAMES = 20  # Repeated contact with one actor within 2 s is one collision.


class DriveMetrics:
    def __init__(self) -> None:
        self._states: list[EgoState] = []
        self._inference: list[float] = []
        self._previous_light: tuple[int, bool] | None = None
        self._last_contact: dict[int, int] = {}
        self.collisions = {"vehicle": 0, "pedestrian": 0, "static": 0}
        self.red_light_violations = 0
        self.lane_invasions = 0
        self.solid_line_crossings = 0
        self.offroad_steps = 0
        self.safety_interventions = 0

    def update(self, state: EgoState, *, inference_seconds: float, traffic_light: tuple[int, bool] | None,
               offroad: bool = False, intervention: bool = False) -> None:
        """Record one model step; ``traffic_light`` is (id, is_red) inside a light's trigger volume."""
        moved = self._states and math.dist((state.x, state.y), (self._states[-1].x, self._states[-1].y)) > 0.1
        if self._previous_light is not None and self._previous_light[1] and traffic_light is None and moved:
            self.red_light_violations += 1
        self._previous_light = traffic_light
        self._states.append(state)
        self._inference.append(inference_seconds)
        self.offroad_steps += offroad
        self.safety_interventions += intervention

    def record_collision(self, type_id: str, actor_id: int, frame: int) -> None:
        previous = self._last_contact.get(actor_id)
        self._last_contact[actor_id] = frame
        if previous is not None and frame - previous <= _COLLISION_DEBOUNCE_FRAMES:
            return
        kind = "pedestrian" if type_id.startswith("walker.") else "vehicle" if type_id.startswith("vehicle.") else "static"
        self.collisions[kind] += 1

    def record_lane_invasion(self, marking_types: list[str]) -> None:
        self.lane_invasions += 1
        self.solid_line_crossings += any("Solid" in kind for kind in marking_types)

    def summary(self, route_completion: float | None = None) -> dict:
        distance = sum(math.dist((a.x, a.y), (b.x, b.y)) for a, b in zip(self._states, self._states[1:]))
        speeds = [s.speed_kmh for s in self._states]
        weighted = sum(PENALTIES[kind] * count for kind, count in self.collisions.items())
        penalty = 1 / (1 + weighted + PENALTIES["red_light"] * self.red_light_violations)
        steps = len(self._states)
        return {
            "steps": steps,
            "distance_m": round(distance, 2),
            "mean_speed_kmh": round(sum(speeds) / steps, 2) if steps else 0.0,
            "max_speed_kmh": round(max(speeds, default=0.0), 2),
            "collisions": dict(self.collisions),
            "collisions_per_km": sum(self.collisions.values()) / (distance / 1000) if distance else None,
            "red_light_violations": self.red_light_violations,
            "lane_invasions": self.lane_invasions,
            "solid_line_crossings": self.solid_line_crossings,
            "offroad_ratio": self.offroad_steps / steps if steps else 0.0,
            "safety_interventions": self.safety_interventions,
            "mean_inference_seconds": sum(self._inference) / steps if steps else None,
            "max_inference_seconds": max(self._inference, default=None),
            "route_completion": route_completion,
            "infraction_penalty": penalty,
            "driving_score": None if route_completion is None else route_completion * penalty,
        }
