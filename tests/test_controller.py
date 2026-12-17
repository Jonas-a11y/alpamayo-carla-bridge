import math
from types import SimpleNamespace

import pytest
import numpy as np

from bridge import TrajectoryController
from bridge.ego_motion import EgoState
from bridge.utils import ego_to_world, world_to_ego


def straight(speed_kmh):
    return [[speed_kmh / 3.6 * step / 10, 0] for step in range(1, 65)]


def test_default_throttle_can_exceed_point_six_and_reach_full_gas():
    controller = TrajectoryController()
    assert controller.compute(straight(8), 0).throttle == pytest.approx(0.8)
    command = controller.compute(straight(20), 0)
    assert command.throttle == 1.0 and command.brake == 0


@pytest.mark.parametrize("enabled", [False, True])
def test_trajectory_smoothing_reduces_speed_jitter_without_changing_raw_predictions(enabled):
    controller = TrajectoryController({"controller": {"trajectory_smoothing": enabled}})
    previous = straight(10)
    controller.prepare_trajectory(previous, EgoState(timestamp_us=1_000_000))
    raw = straight(20)
    # No actual movement: a stale positional offset must not inflate the first segment's speed.
    result = controller.prepare_trajectory(raw, EgoState(timestamp_us=1_100_000))
    controller.compute(result, 0)
    assert controller.desired_speed_kmh == pytest.approx(16 if enabled else 20)
    assert raw == straight(20) and previous == straight(10)
    # An unsupported final segment uses only the current prediction, without a positional jump.
    assert np.subtract(result[-1], result[-2]) == pytest.approx(np.subtract(raw[-1], raw[-2]))
    third = controller.prepare_trajectory(raw, EgoState(timestamp_us=1_200_000))
    controller.compute(third, 0)
    assert controller.desired_speed_kmh == pytest.approx(18.4 if enabled else 20)


def test_smoothing_aligns_a_curved_plan_in_time_and_the_current_rotated_ego_frame():
    controller = TrajectoryController({"controller": {"trajectory_smoothing": True}})
    old = EgoState(x=100, y=-200, yaw=30, timestamp_us=1_000_000)
    path = lambda t: (8 * t, 0.3 * t * t)
    previous = [list(path(step / 10)) for step in range(1, 65)]
    controller.prepare_trajectory(previous, old)
    origin = ego_to_world(*path(0.2), old.x, old.y, math.radians(old.yaw))
    current = EgoState(x=origin[0], y=origin[1], yaw=45, timestamp_us=1_200_000)
    raw = [list(world_to_ego(*ego_to_world(*path(0.2 + step / 10), old.x, old.y, math.radians(old.yaw)),
                             current.x, current.y, math.radians(current.yaw))) for step in range(1, 65)]
    np.testing.assert_allclose(controller.prepare_trajectory(raw, current), raw, atol=1e-10)


@pytest.mark.parametrize("stop", [[], [[0, 0]] * 64, [[-step / 100, 0] for step in range(1, 65)]])
def test_smoothing_obeys_new_stop_predictions_and_clears_old_motion(stop):
    controller = TrajectoryController({"controller": {"trajectory_smoothing": True}})
    controller.prepare_trajectory(straight(20), EgoState(timestamp_us=1_000_000))
    result = controller.prepare_trajectory(stop, EgoState(timestamp_us=1_100_000))
    assert result == stop
    command = controller.compute(result, 5)
    assert command.throttle == 0 and command.brake > 0
    fresh = straight(2)
    assert controller.prepare_trajectory(fresh, EgoState(timestamp_us=1_200_000)) == fresh


@pytest.mark.parametrize("reset", [False, True])
def test_smoothing_discards_an_expired_plan_or_history_from_another_run(reset):
    controller = TrajectoryController({"controller": {"trajectory_smoothing": True}})
    controller.prepare_trajectory(straight(20), EgoState(timestamp_us=1_000_000))
    if reset:
        controller.reset()
    timestamp = 1_100_000 if reset else 8_000_000
    fresh = straight(2)
    assert controller.prepare_trajectory(fresh, EgoState(timestamp_us=timestamp)) == fresh


def test_same_speed_error_produces_same_command_with_different_speed_caps():
    commands = []
    for cap in (30, 60):
        controller = TrajectoryController({"controller": {"target_speed_kmh": cap}})
        commands.append(controller.compute(straight(3.6), current_speed_kmh=2.6))
        assert controller.desired_speed_kmh == pytest.approx(3.6)
    assert all(cmd.throttle == pytest.approx(0.1) and cmd.brake == 0 for cmd in commands)


def test_planned_acceleration_adds_throttle_without_inflating_the_speed_target():
    acceleration = 0.6
    trajectory = [[t + 0.5 * acceleration * t * t, 0] for t in (step / 10 for step in range(1, 65))]
    baseline = TrajectoryController()
    controller = TrajectoryController({"controller": {"acceleration_feedforward": 0.45}})
    old_command = baseline.compute(trajectory, 3.6)
    command = controller.compute(trajectory, 3.6)
    assert controller.desired_speed_kmh == pytest.approx(4.68)
    assert controller.desired_speed_kmh == baseline.desired_speed_kmh
    assert controller.planned_acceleration_ms2 == pytest.approx(acceleration)
    assert command.throttle == pytest.approx(old_command.throttle + 0.45 * acceleration)
    assert command.brake == 0


def test_acceleration_feedforward_respects_speed_and_actuator_limits():
    trajectory = [[2 * t + t * t, 0] for t in (step / 10 for step in range(1, 65))]
    controller = TrajectoryController({"controller": {
        "acceleration_feedforward": 0.45, "target_speed_kmh": 6, "max_throttle": 0.4}})
    command = controller.compute(trajectory, 0)
    assert controller.desired_speed_kmh == 6
    assert controller.planned_acceleration_ms2 == pytest.approx(2)
    assert command.throttle == 0.4 and command.brake == 0
    for speed in (9, 6):
        command = controller.compute(trajectory, speed)
        assert command.throttle == 0
    command = controller.compute([[0, 0]] * 64, 0)
    assert command.throttle == 0 and command.brake == 0.8
    assert controller.planned_acceleration_ms2 == 0


def test_lower_resampled_target_does_not_brake_a_vehicle_still_below_target():
    controller = TrajectoryController()
    controller.compute(straight(10), current_speed_kmh=0)
    command = controller.compute(straight(2), current_speed_kmh=0)
    assert command.throttle > 0
    assert command.brake == 0
    command = controller.compute(straight(2), current_speed_kmh=10)
    assert command.throttle == 0
    assert command.brake > 0


def test_stop_prediction_holds_brakes_despite_noise_and_distant_future_motion():
    controller = TrajectoryController()
    noisy_stop = [[(-1)**i * 0.0001, 0] for i in range(10)]
    trajectory = noisy_stop + [[i, i / 10] for i in range(1, 55)]
    command = controller.compute(trajectory, current_speed_kmh=0)
    assert command.throttle == 0
    assert command.brake == 0.8
    assert command.steer == 0
    assert controller.desired_speed_kmh == 0


def test_braking_derivative_cannot_accelerate_while_still_above_the_target():
    controller = TrajectoryController()
    controller.compute(straight(2), 20)
    command = controller.compute(straight(2), 3)
    assert command.throttle == 0
    assert command.brake >= 0
    command = controller.compute([[0, 0]] * 64, 0.5)
    assert command.throttle == 0 and command.brake >= 0.25


def test_reverse_prefix_is_a_stop_in_a_forward_only_bridge():
    reverse = [[-0.01 * step, 0] for step in range(1, 11)]
    trajectory = reverse + straight(10)[10:]
    controller = TrajectoryController()
    command = controller.compute(trajectory, 0)
    assert controller.desired_speed_kmh == 0
    assert command.throttle == 0 and command.brake > 0


@pytest.mark.parametrize("ue5", [False, True])
def test_circular_path_uses_measured_vehicle_geometry_and_steering_sign(ue5):
    # World-space centimetres: the car faces +Y far from the world origin.
    wheels = [SimpleNamespace(position=SimpleNamespace(x=x, y=y, z=35), max_steer_angle=angle)
              for x, y, angle in [(10380, 550, 35), (10220, 550, 35),
                                  (10380, 250, 0), (10220, 250, 0)]]
    if ue5:
        for wheel in wheels:
            p = wheel.position
            wheel.location = SimpleNamespace(x=p.x / 100, y=p.y / 100, z=p.z / 100)
            del wheel.position
    vehicle = SimpleNamespace(get_physics_control=lambda: SimpleNamespace(wheels=wheels,
        steering_curve=[SimpleNamespace(x=0, y=1), SimpleNamespace(x=20, y=0.5)]))
    commands = []
    for direction in (-1, 1):
        controller = TrajectoryController()
        controller.configure_vehicle(vehicle)
        radius = 12
        path = [[radius * math.sin(step / 100), direction * radius * (1 - math.cos(step / 100))]
                for step in range(1, 65)]
        for _ in range(10):
            command = controller.compute(path, 10)
        expected = -direction * math.atan(3 / radius) / (math.radians(35) * 0.75)
        assert command.steer == pytest.approx(expected)
        commands.append(command)
    assert commands[0].steer == pytest.approx(-commands[1].steer)
