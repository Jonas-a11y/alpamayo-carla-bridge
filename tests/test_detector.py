import sys
from types import SimpleNamespace

import numpy as np
import pytest

from bridge import load_config
from bridge.detector import Detection, ObjectDetector, blocking_detection
from bridge.video_composer import project_trajectory


class Boxes:
    def __init__(self, xyxy, cls, conf):
        self.xyxy, self.cls, self.conf = (SimpleNamespace(cpu=lambda v=np.array(v, float): SimpleNamespace(numpy=lambda: v))
                                          for v in (xyxy, cls, conf))


def test_detector_feeds_bgr_and_locates_road_users_on_the_ground(monkeypatch):
    config = load_config()
    camera = config["cameras"]["front_wide"]
    size = (1280, 720)
    u, v = project_trajectory([[15.0, 0.0]], camera, size, config["vehicle"]["rear_axle_x"])[0]
    calls = []

    class YOLO:
        def __init__(self, weights):
            calls.append(weights)

        def predict(self, image, **kwargs):
            calls.append((image[0, 0].tolist(), kwargs))
            return [SimpleNamespace(names={0: "person", 2: "car", 9: "traffic light"},
                                    boxes=Boxes([[u - 40, v - 80, u + 40, v], [10, 10, 20, 20]], [2, 9], [0.9, 0.8]))]

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=YOLO))
    detector = ObjectDetector(config)
    detector.load()
    rgb = np.zeros((size[1], size[0], 3), np.uint8)
    rgb[..., 0] = 255
    detections = detector.detect(rgb)
    assert calls[0] == "yolo26n.pt"
    assert calls[1][0] == [0, 0, 255] and calls[1][1]["verbose"] is False
    assert [d.label for d in detections] == ["car", "traffic light"]
    assert detections[0].ground_xy == pytest.approx([15.0, 0.0], abs=0.05)
    assert detections[1].ground_xy is None


def car(x, y):
    return Detection("car", 0.9, [0, 0, 1, 1], [x, y])


@pytest.mark.parametrize("obstacle, speed, blocked", [
    ((12, 0.5), 36, True),    # 10 m/s needs 10 m + 4 m margin
    ((20, 0.5), 36, False),   # beyond the stopping envelope
    ((12, 3.5), 36, False),   # adjacent lane
    ((-3, 0), 36, False),     # behind the ego origin
    ((30, 0), 72, True),      # 20 m/s needs 40 m + 4 m
])
def test_blocking_detection_uses_stopping_distance_and_the_planned_path(obstacle, speed, blocked):
    path = [[i * 1.0, 0.0] for i in range(1, 65)]
    assert (blocking_detection([car(*obstacle)], path, speed) is not None) is blocked


def test_blocking_detection_follows_a_curved_plan_and_ignores_non_road_users():
    curve = [[i * 0.5, (i * 0.5) ** 2 / 20] for i in range(1, 65)]
    assert blocking_detection([car(10, 5)], curve, 36) is not None
    assert blocking_detection([car(10, 0)], curve, 36) is None
    light = Detection("traffic light", 0.9, [0, 0, 1, 1], [10, 5])
    assert blocking_detection([light], curve, 36) is None


def test_video_frame_draws_detector_boxes_and_marks_safety_braking(tmp_path):
    import json
    from PIL import Image
    from bridge.video_composer import VideoComposer

    config = load_config()
    config["detector"] = {"enabled": True, "camera": "front_wide"}
    (tmp_path / "frames").mkdir()
    Image.new("RGB", (640, 360), (0, 0, 0)).save(tmp_path / "frames" / "step_0001_front_wide.jpg")
    (tmp_path / "metadata.json").write_text(json.dumps({"config": config}))
    record = {"step": 1, "ego_state": {"timestamp_us": 0}, "control": {"brake": 1.0},
              "nav_text": "Turn left in 30 m.", "safety_override": True,
              "detections": [{"label": "car", "confidence": 0.9, "box": [100, 100, 300, 250], "ground_xy": [8, 0]}]}
    composer = VideoComposer(tmp_path, config)
    composer._start_timestamp_us, composer._bev_bounds = 0, (np.array([-2, -2]), np.array([2, 2]))
    plain = composer._render_frame({**record, "detections": [], "safety_override": False}, 0, 1, [[0, 0]], [])
    marked = composer._render_frame(record, 0, 1, [[0, 0]], [])
    diff = np.abs(np.asarray(marked, int) - np.asarray(plain, int)).sum(axis=2)
    camera_w, row_h = 1920 // 3, 1080 // 3
    assert diff[:row_h, camera_w:2 * camera_w].sum() > 0          # box in the front_wide tile
    assert diff[1080 - int(1080 * 0.09):].sum() > 0                # safety brake in the status bar
