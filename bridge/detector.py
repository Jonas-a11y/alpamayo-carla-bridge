"""Optional YOLO object detection and a conservative planned-path safety monitor.

The detector observes one bridge camera; it never alters Alpamayo inputs.
Ultralytics is an optional AGPL-3.0 dependency (``pip install .[yolo]``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from .camera_geometry import ground_points

# COCO classes that the safety monitor treats as road users.
ROAD_USERS = ("person", "bicycle", "car", "motorcycle", "bus", "truck")


@dataclass
class Detection:
    label: str
    confidence: float
    box: list[float]  # x1, y1, x2, y2 pixels in the detector camera image
    ground_xy: list[float] | None  # Box bottom centre on the flat road, ego forward/left metres

    def to_dict(self) -> dict:
        return asdict(self)


class ObjectDetector:
    """Run a pretrained YOLO model on the configured camera's RGB frames."""

    def __init__(self, config: dict[str, Any]) -> None:
        cfg = config.get("detector", {})
        self.camera = cfg.get("camera", "front_wide")
        self._weights = cfg.get("weights", "yolo26n.pt")
        self._confidence = cfg.get("confidence", 0.35)
        self._device = cfg.get("device", config.get("alpamayo", {}).get("device", "cuda"))
        # Camera spawning writes the effective mounting height back into this dictionary.
        self._cameras = config["cameras"]
        self._ego_origin_x = config.get("vehicle", {}).get("rear_axle_x", 0.0)
        self._model = None

    def load(self) -> None:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self._weights)

    def detect(self, rgb: np.ndarray) -> list[Detection]:
        # Ultralytics interprets numpy images as OpenCV BGR.
        result = self._model.predict(np.ascontiguousarray(rgb[..., ::-1]), conf=self._confidence,
                                     device=self._device, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        if not len(boxes):
            return []
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        bottoms = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]))
        size = (rgb.shape[1], rgb.shape[0])
        grounds = ground_points(bottoms, self._cameras[self.camera], size, self._ego_origin_x)
        return [Detection(result.names[c], round(float(p), 3), [round(float(v), 1) for v in box],
                          None if np.isnan(g).any() else [round(float(v), 2) for v in g])
                for c, p, box, g in zip(classes, confidences, boxes, grounds)]


def blocking_detection(detections: list[Detection], trajectory: list[list[float]], speed_kmh: float, *,
                       half_width_m: float = 1.5, deceleration_ms2: float = 5.0,
                       margin_m: float = 4.0) -> Detection | None:
    """Return the nearest road user on the planned path inside the stopping envelope.

    Distances come from a flat-road monocular estimate, so the envelope is
    deliberately generous. Objects within ``half_width_m`` of the path count.
    """
    speed = speed_kmh / 3.6
    reach = speed * speed / (2 * deceleration_ms2) + margin_m
    path = np.array([[0.0, 0.0], *trajectory], dtype=float)
    start, segment = path[:-1], np.diff(path, axis=0)
    lengths = np.maximum((segment ** 2).sum(axis=1), 1e-9)
    blocking = []
    for detection in detections:
        if detection.label not in ROAD_USERS or detection.ground_xy is None:
            continue
        point = np.asarray(detection.ground_xy)
        if not 0 < point[0] <= reach:
            continue
        along = np.clip(((point - start) * segment).sum(axis=1) / lengths, 0, 1)
        lateral = np.hypot(*(start + segment * along[:, None] - point).T).min()
        if lateral <= half_width_m:
            blocking.append((point[0], detection))
    return min(blocking, key=lambda item: item[0])[1] if blocking else None
