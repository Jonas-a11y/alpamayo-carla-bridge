import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from bridge.ego_motion import EgoState
from bridge.navigation import RouteNavigator, route_to_nav_text


def arc(radius, degrees, start, heading, left, spacing=1.0):
    """Points of a circular turn in the model frame (x forward, y left)."""
    sign = 1 if left else -1
    angles = np.linspace(0, math.radians(degrees), max(2, int(radius * math.radians(degrees) / spacing)))
    cx, cy = start[0] - sign * radius * math.sin(heading), start[1] + sign * radius * math.cos(heading)
    return np.column_stack((cx + sign * radius * np.sin(heading + sign * angles),
                            cy - sign * radius * np.cos(heading + sign * angles)))


@pytest.mark.parametrize("left", [True, False])
def test_route_text_reports_turns_in_the_trained_wording(left):
    straight = np.column_stack((np.arange(0, 21.0), np.zeros(21)))
    route = np.vstack((straight, arc(8, 90, (20, 0), 0, left)[1:]))
    text = route_to_nav_text(np.column_stack((route, np.zeros(len(route)))))
    distance = int(text.split()[-1][:-1])
    assert text.startswith(f"Turn {'left' if left else 'right'} in ") and text.endswith("m")
    assert 23 <= distance <= 30


def test_route_text_ignores_yaw_offsets_far_turns_and_empty_routes():
    angle = math.radians(12)
    offset = np.column_stack((np.arange(60.0) * math.cos(angle), np.arange(60.0) * math.sin(angle), np.zeros(60)))
    assert route_to_nav_text(offset) == "Continue straight"
    far = np.vstack((np.column_stack((np.arange(0, 61.0), np.zeros(61))), arc(8, 90, (60, 0), 0, True)[1:]))
    assert route_to_nav_text(np.column_stack((far, np.zeros(len(far))))) == "Continue straight"
    assert route_to_nav_text(np.empty((0, 3))) is None


class Lane:
    """Polyline lane in CARLA world coordinates with successor lanes."""

    def __init__(self, points, junction=False):
        self.points = np.asarray(points, float)
        self.cumulative = np.concatenate(([0], np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))))
        self.successors = []
        self.junction = junction


class Waypoint:
    def __init__(self, lane, s):
        self.lane, self.s = lane, s
        x = np.interp(s, lane.cumulative, lane.points[:, 0])
        y = np.interp(s, lane.cumulative, lane.points[:, 1])
        self.transform = SimpleNamespace(location=SimpleNamespace(x=float(x), y=float(y), z=0.0))
        self.is_junction = lane.junction

    def next(self, distance):
        s = self.s + distance
        if s <= self.lane.cumulative[-1]:
            return [Waypoint(self.lane, s)]
        rest = s - self.lane.cumulative[-1]
        return [Waypoint(lane, min(rest, lane.cumulative[-1])) for lane in self.lane.successors]


class Map:
    """Approach lane along +x, then a junction with a straight and a right-turn branch.

    CARLA's world Y points right, so a right turn bends towards +y.
    """

    def __init__(self):
        approach = Lane([[0, 0], [40, 0]])
        straight = Lane([[40, 0], [60, 0]], junction=True)
        turn = Lane(np.column_stack((40 + 10 * np.sin(np.linspace(0, math.pi / 2, 20)),
                                     10 - 10 * np.cos(np.linspace(0, math.pi / 2, 20)))), junction=True)
        after_straight = Lane([[60, 0], [600, 0]])
        after_turn = Lane([[50, 10], [50, 600]])
        approach.successors = [straight, turn]
        straight.successors = [after_straight]
        turn.successors = [after_turn]
        self.lanes = [approach, straight, turn, after_straight, after_turn]

    def get_waypoint(self, location, **kwargs):
        best = min(((lane, s) for lane in self.lanes for s in np.arange(0, lane.cumulative[-1], 0.5)),
                   key=lambda item: math.dist((location.x, location.y), (
                       np.interp(item[1], item[0].cumulative, item[0].points[:, 0]),
                       np.interp(item[1], item[0].cumulative, item[0].points[:, 1]))))
        return Waypoint(*best)


@pytest.fixture
def carla(monkeypatch):
    module = SimpleNamespace(Location=lambda x=0, y=0, z=0: SimpleNamespace(x=x, y=y, z=z))
    monkeypatch.setitem(sys.modules, "carla", module)


def ego(x, y=0.0, yaw=0.0):
    return EgoState(x=x, y=y, yaw=yaw)


@pytest.mark.parametrize("seed", range(6))
def test_navigator_commits_to_a_branch_announces_it_and_tracks_completion(carla, seed):
    navigator = RouteNavigator(Map(), length_m=200, seed=seed)
    navigator.plan(SimpleNamespace(x=0, y=0, z=0))
    turning = navigator.route_xy[-1][1] > 100
    text = navigator.update(ego(10))
    if turning:
        assert text.startswith("Turn right in ") and 30 <= int(text.split()[-1][:-1]) <= 40
    else:
        assert text == "Continue straight"
    assert navigator.completion == pytest.approx(10 / 200, abs=0.02)
    navigator.update(ego(30))
    assert navigator.completion == pytest.approx(30 / 200, abs=0.02)
    assert navigator.replans == 0


def test_navigator_replans_after_leaving_the_route_and_keeps_completed_distance(carla):
    navigator = RouteNavigator(Map(), length_m=200, seed=0)
    navigator.plan(SimpleNamespace(x=0, y=0, z=0))
    navigator.update(ego(30))
    navigator.update(ego(30, y=-20))      # far beside every lane
    navigator.update(ego(30, y=-20))      # still off the road: one replan per step at most
    assert navigator.replans == 2
    assert navigator.completion == pytest.approx(30 / 200, abs=0.02)
    assert navigator.update(ego(32)) is not None
