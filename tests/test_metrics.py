import pytest

from bridge.ego_motion import EgoState
from bridge.metrics import DriveMetrics


def state(step, x, speed=36.0):
    return EgoState(x=x, speed_kmh=speed, frame=step, timestamp_us=step * 100_000)


def test_summary_counts_distance_infractions_and_leaderboard_style_penalty():
    metrics = DriveMetrics()
    for step in range(1, 21):
        light = (7, True) if step in (5, 6) else (8, step < 15) if step in (14, 15) else None
        metrics.update(state(step, step * 1.0), inference_seconds=0.5, traffic_light=light,
                       offroad=step == 10, intervention=step == 11)
    metrics.record_collision("vehicle.dodge.charger", 42, frame=3)
    metrics.record_collision("vehicle.dodge.charger", 42, frame=8)    # same contact, debounced
    metrics.record_collision("walker.pedestrian.0001", 50, frame=12)
    metrics.record_collision("static.prop.bin", 60, frame=15)
    metrics.record_lane_invasion(["Broken"])
    metrics.record_lane_invasion(["Solid", "Broken"])
    summary = metrics.summary(route_completion=0.5)
    assert summary["steps"] == 20 and summary["distance_m"] == pytest.approx(19.0)
    assert summary["collisions"] == {"vehicle": 1, "pedestrian": 1, "static": 1}
    assert summary["collisions_per_km"] == pytest.approx(3 / 0.019)
    assert summary["red_light_violations"] == 1
    assert summary["lane_invasions"] == 2 and summary["solid_line_crossings"] == 1
    assert summary["offroad_ratio"] == pytest.approx(0.05)
    assert summary["safety_interventions"] == 1
    assert summary["mean_inference_seconds"] == pytest.approx(0.5)
    penalty = 1 / (1 + 0.7 + 1.0 + 0.6 + 0.4)
    assert summary["infraction_penalty"] == pytest.approx(penalty)
    assert summary["driving_score"] == pytest.approx(0.5 * penalty)


def test_red_exit_counts_while_a_stationary_wait_and_unrouted_runs_are_not_scored():
    metrics = DriveMetrics()
    metrics.update(state(1, 0), inference_seconds=0.1, traffic_light=(3, True))
    metrics.update(state(2, 1), inference_seconds=0.1, traffic_light=None, offroad=False, intervention=False)
    metrics.record_collision("vehicle.a", 1, frame=1)
    metrics.record_collision("vehicle.a", 1, frame=40)   # separate contact after more than two seconds
    summary = metrics.summary()
    assert summary["red_light_violations"] == 1
    assert summary["collisions"]["vehicle"] == 2
    assert summary["route_completion"] is None and summary["driving_score"] is None
    stopped = DriveMetrics()
    stopped.update(state(1, 0, speed=0), inference_seconds=0.1, traffic_light=(3, True))
    stopped.update(state(2, 0, speed=0), inference_seconds=0.1, traffic_light=None)
    assert stopped.summary()["red_light_violations"] == 0
