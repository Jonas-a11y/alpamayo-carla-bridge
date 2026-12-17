"""Geometric path tracking and longitudinal PID control for CARLA."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from .ego_motion import EgoState
from .utils import ego_to_world, world_to_ego

logger = logging.getLogger(__name__)


@dataclass
class PIDState:
    """Internal state of a single PID controller.

    Attributes:
        kp: Proportional gain.
        ki: Integral gain.
        kd: Derivative gain.
        integral: Accumulated integral term.
        prev_signal: Previous error or negative measurement for differentiation.
    """

    kp: float = 1.0
    ki: float = 0.0
    kd: float = 0.1
    integral: float = 0.0
    prev_signal: float | None = None

    def step(self, error: float, dt: float = 0.1, *, measurement: float | None = None) -> float:
        """Compute a single PID update.

        Args:
            error: Current error signal.
            dt: Time step in seconds.
            measurement: Differentiate this measurement instead of changing setpoints.

        Returns:
            PID output value.
        """
        self.integral += error * dt
        signal = error if measurement is None else -measurement
        derivative = (signal - self.prev_signal) / dt if dt > 0 and self.prev_signal is not None else 0.0
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.prev_signal = signal
        return output

    def reset(self) -> None:
        """Reset accumulated state."""
        self.integral = 0.0
        self.prev_signal = None


@dataclass
class VehicleCommand:
    """Desired vehicle control output.

    Attributes:
        throttle: Throttle value in [0, 1].
        steer: Steering value in [-1, 1] (positive = right).
        brake: Brake value in [0, 1].
    """

    throttle: float = 0.0
    steer: float = 0.0
    brake: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        """Serialise to a plain dict."""
        return {
            "throttle": round(self.throttle, 4),
            "steer": round(self.steer, 4),
            "brake": round(self.brake, 4),
        }


@dataclass
class TrajectoryController:
    """Pure-pursuit steering with PID speed control.

    Steering uses rear-axle path curvature and the vehicle's wheel geometry.
    The longitudinal PID tracks the first-second mean speed, with optional
    feed-forward from the planned velocity slope to improve acceleration response.

    Args:
        config: Full config dict (expects ``controller`` section).
    """

    config: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ctrl = self.config.get("controller", {})

        lon_gains = ctrl.get("longitudinal_pid", [0.1, 0.0, 0.005])

        self._longitudinal_pid = PIDState(kp=lon_gains[0], ki=lon_gains[1], kd=lon_gains[2])
        self.wheelbase_m = ctrl.get("wheelbase_m", 2.8)
        self.max_wheel_angle_rad = math.radians(ctrl.get("max_wheel_angle_deg", 70.0))
        self._steering_curve = ctrl.get("steering_curve", [(0, 1)])

        self._target_speed_kmh: float = ctrl.get("target_speed_kmh", 30.0)
        if not math.isfinite(self._target_speed_kmh) or self._target_speed_kmh <= 0:
            raise ValueError("controller.target_speed_kmh must be finite and positive")
        self._max_throttle: float = ctrl.get("max_throttle", 1.0)
        self._smooth_trajectory = ctrl.get("trajectory_smoothing", False)
        self._previous_plan: tuple[int, np.ndarray] | None = None
        self._acceleration_feedforward: float = ctrl.get("acceleration_feedforward", 0.0)
        self._max_brake: float = ctrl.get("max_brake", 0.8)
        self._max_steer: float = ctrl.get("max_steer", 0.7)
        self._dt: float = self.config.get("carla", {}).get("fixed_delta", 0.1)
        self.desired_speed_kmh: float = 0.0
        self.planned_acceleration_ms2: float = 0.0
        self._previous_steer = 0.0

    def configure_vehicle(self, vehicle: Any) -> None:
        """Read wheel centres: UE4 position is cm; UE5 location is metres."""
        physics = vehicle.get_physics_control()
        wheels = physics.wheels
        ue5 = hasattr(wheels[0], "location")
        positions = [wheel.location if ue5 else wheel.position for wheel in wheels]
        front_left, front_right, rear_left, rear_right = positions
        front = [(getattr(front_left, axis) + getattr(front_right, axis)) / 2 for axis in ("x", "y", "z")]
        rear = [(getattr(rear_left, axis) + getattr(rear_right, axis)) / 2 for axis in ("x", "y", "z")]
        self.wheelbase_m = math.dist(front, rear) * (1 if ue5 else 0.01)
        max_angle = max(w.max_steer_angle for w in wheels)
        self.max_wheel_angle_rad = math.radians(max_angle)
        self._steering_curve = sorted((point.x, point.y) for point in physics.steering_curve)
        if self.wheelbase_m <= 0 or max_angle <= 0:
            raise ValueError("The trajectory controller requires a steerable vehicle with a positive wheelbase")
        self.config.setdefault("controller", {}).update(
            wheelbase_m=self.wheelbase_m, max_wheel_angle_deg=max_angle, steering_curve=self._steering_curve)
        logger.info("Controller geometry: wheelbase %.3f m, maximum wheel angle %.1f degrees",
                    self.wheelbase_m, max_angle)

    # ------------------------------------------------------------------
    # Main control method
    # ------------------------------------------------------------------

    def prepare_trajectory(self, trajectory: List[List[float]], state: EgoState) -> List[List[float]]:
        """Optionally blend 60% current waypoints with 40% of the aligned prior plan.

        Simulation timestamps align the horizons; the prior plan's remaining
        displacements are rotated into the current ego frame and reanchored
        at the measured pose. This avoids turning tracking error into a false
        first-segment speed. A stop/reverse plan immediately clears history.
        """
        if not self._smooth_trajectory:
            return trajectory
        if not trajectory or self._speed_and_acceleration_from_trajectory(trajectory)[0] < 0.1:
            self._previous_plan = None
            return trajectory

        points = np.array(trajectory, dtype=float)
        future_times = np.arange(1, len(points) + 1) * 0.1
        if self._previous_plan is not None:
            timestamp_us, world_points = self._previous_plan
            elapsed = (state.timestamp_us - timestamp_us) / 1_000_000
            times = np.arange(len(world_points)) * 0.1
            query = elapsed + future_times
            valid = query <= times[-1] + 1e-9
            if valid.any():
                anchor = [np.interp(elapsed, times, world_points[:, axis]) for axis in (0, 1)]
                remaining = np.column_stack([np.interp(query[valid], times, world_points[:, axis])
                                             for axis in (0, 1)])
                aligned = np.array([world_to_ego(x, y, *anchor, math.radians(state.yaw))
                                    for x, y in remaining])
                segments = np.diff(points, axis=0, prepend=[[0, 0]])
                previous_segments = np.diff(aligned, axis=0, prepend=[[0, 0]])
                segments[valid] = 0.6 * segments[valid] + 0.4 * previous_segments
                # Continue with new segments beyond the old horizon, without an endpoint jump.
                points = np.cumsum(segments, axis=0)
        result = points.tolist()
        self._previous_plan = (state.timestamp_us, np.array([[state.x, state.y]] +
            [ego_to_world(x, y, state.x, state.y, math.radians(state.yaw)) for x, y in result]))
        return result

    def compute(
        self,
        trajectory: List[List[float]],
        current_speed_kmh: float,
    ) -> VehicleCommand:
        """Compute throttle, steer, and brake from the predicted trajectory.

        Spatial lookahead selects a pure-pursuit point; the speed target uses
        the plan's first second independently of that steering point.

        Args:
            trajectory: List of ``[x, y]`` waypoints in ego frame
                        (x = forward, y = left).
            current_speed_kmh: Current ego speed in km/h.

        Returns:
            A :class:`VehicleCommand`.
        """
        if not trajectory:
            self.reset()
            return VehicleCommand(brake=self._max_brake)

        self.desired_speed_kmh, self.planned_acceleration_ms2 = self._speed_and_acceleration_from_trajectory(trajectory)
        # Hold a planned standstill instead of feeding numerical waypoint noise to throttle.
        if self.desired_speed_kmh < 0.1 and current_speed_kmh < 0.1:
            self.reset()
            return VehicleCommand(brake=self._max_brake)

        ahead = [point for point in trajectory if point[0] > 0]
        steer_raw = 0.0
        if ahead:
            lookahead_m = min(15.0, 3.0 + 0.5 * current_speed_kmh / 3.6)
            x, y = next((point for point in ahead if math.hypot(*point) >= lookahead_m), ahead[-1])
            # Alpamayo Y is left-positive; CARLA normalized steering is right-positive.
            curvature = -2 * y / (x * x + y * y)
            steering_scale = float(np.interp(current_speed_kmh, *zip(*self._steering_curve)))
            if steering_scale > 0:
                steer_raw = math.atan(self.wheelbase_m * curvature) / (self.max_wheel_angle_rad * steering_scale)
        steer_limit = min(self._max_steer, self._previous_steer + self._dt)
        steer_lower = max(-self._max_steer, self._previous_steer - self._dt)
        steer = max(steer_lower, min(steer_limit, steer_raw))
        self._previous_steer = steer

        # ------ Longitudinal control (speed) ------
        # Desired speed from trajectory spacing (clamped to target).
        speed_error = self.desired_speed_kmh - current_speed_kmh

        # Differentiate measured speed: resampling a lower target must not brake a
        # stationary vehicle that is still below its positive target speed.
        accel_raw = self._longitudinal_pid.step(speed_error, self._dt, measurement=current_speed_kmh)
        # Rapid braking can make the derivative positive while still overspeed.
        # It must not turn an unmet deceleration request into throttle.
        if speed_error <= 0:
            accel_raw = min(accel_raw, 0.0)
        elif self.planned_acceleration_ms2 > 0:
            accel_raw += self._acceleration_feedforward * self.planned_acceleration_ms2
        if self.desired_speed_kmh < 0.1:
            accel_raw = min(accel_raw, -0.25)

        if accel_raw >= 0:
            throttle = min(accel_raw, self._max_throttle)
            brake = 0.0
        else:
            throttle = 0.0
            brake = min(abs(accel_raw), self._max_brake)

        cmd = VehicleCommand(throttle=throttle, steer=steer, brake=brake)
        logger.debug(
            "Control: throttle=%.3f, steer=%.3f, brake=%.3f (speed=%.1f, desired=%.1f)",
            cmd.throttle,
            cmd.steer,
            cmd.brake,
            current_speed_kmh,
            self.desired_speed_kmh,
        )
        return cmd

    def reset(self) -> None:
        """Reset PID state (call between runs)."""
        self._longitudinal_pid.reset()
        self.desired_speed_kmh = 0.0
        self.planned_acceleration_ms2 = 0.0
        self._previous_steer = 0.0
        self._previous_plan = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _speed_and_acceleration_from_trajectory(self, trajectory: List[List[float]]) -> tuple[float, float]:
        """Estimate mean speed and velocity slope over the first predicted second.

        Args:
            trajectory: Waypoints in ego frame.

        Returns:
            Capped target speed in km/h and fitted acceleration in m/s².
        """
        # This bridge drives forward only. Reverse/no-progress plans must not
        # become positive throttle merely because unsigned path length is nonzero.
        if trajectory[min(len(trajectory), 10) - 1][0] <= 0:
            return 0.0, 0.0

        # Published Alpamayo variants predict at 10 Hz, independently of controller dt.
        points = np.asarray(trajectory[:10], dtype=float)
        speeds = np.linalg.norm(np.diff(points, axis=0, prepend=[[0, 0]]), axis=1) / 0.1
        acceleration = 0.0
        if len(speeds) > 1:
            times = np.arange(len(speeds)) * 0.1
            centered = times - times.mean()
            acceleration = float(np.dot(centered, speeds - speeds.mean()) / np.dot(centered, centered))
        return min(float(speeds.mean() * 3.6), self._target_speed_kmh), acceleration
