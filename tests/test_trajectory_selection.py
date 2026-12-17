import math

import pytest

from bridge.ego_motion import EgoState
from bridge.trajectory_selection import CandidateSelector

STRAIGHT = [[t, 0.0] for t in (step / 10 * 10 for step in range(1, 65))]           # 10 m/s ahead
LEFT = [[t, (t / 20) ** 2 * 4] for t in (step / 10 * 10 for step in range(1, 65))]  # curving left


def test_closest_lateral_stays_with_the_previous_cycles_mode():
    selector = CandidateSelector("closest_lateral")
    assert selector.select([LEFT, STRAIGHT], EgoState(timestamp_us=0)) == 0
    # 0.1 s later the ego has followed the left plan by one waypoint; candidate order is swapped.
    x, y = LEFT[0]
    yaw = -math.degrees(math.atan2(LEFT[1][1] - LEFT[0][1], LEFT[1][0] - LEFT[0][0]))  # CARLA yaw is clockwise
    state = EgoState(x=x, y=-y, yaw=yaw, timestamp_us=100_000)
    shifted = [[px - 1, py] for px, py in LEFT[1:]] + [[LEFT[-1][0], LEFT[-1][1]]]
    assert selector.select([STRAIGHT, shifted], state) == 1
    selector.reset()
    assert selector.select([STRAIGHT, shifted], state) == 0


def test_first_strategy_always_takes_candidate_zero():
    selector = CandidateSelector("first")
    selector.select([LEFT, STRAIGHT], EgoState(timestamp_us=0))
    assert selector.select([STRAIGHT, LEFT], EgoState(timestamp_us=100_000)) == 0
    with pytest.raises(ValueError, match="trajectory_selection"):
        CandidateSelector("best")
