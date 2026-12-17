"""CARLA camera rig with frame-matched, timestamped RGB capture."""

from __future__ import annotations

import logging
import math
import queue
import time
from typing import Any

import numpy as np

from .observation import CameraFrame, camera_ids
from .camera_geometry import lens_remap, remap_rgb

logger = logging.getLogger(__name__)


class CameraManager:
    def __init__(self, world: Any, vehicle: Any, config: dict) -> None:
        self._world = world
        self._vehicle = vehicle
        self._cam_cfg = config["cameras"]
        self._renderer = config.get("carla", {}).get("camera_renderer", "raster")
        if self._renderer not in ("raster", "raytraced"):
            raise ValueError("carla.camera_renderer must be raster or raytraced")
        self._names = camera_ids(config.get("alpamayo", {}).get("variant", "edge"))
        self.resolution = tuple(map(int, self._cam_cfg.get("resolution", [800, 600])))
        self.cameras: dict[str, Any] = {}
        self._queues: dict[str, queue.Queue] = {}

    def spawn_all(self) -> None:
        missing = set(self._names) - self._cam_cfg.keys()
        if missing:
            raise ValueError(f"Missing camera configurations: {sorted(missing)}")
        for name in self._names:
            self._spawn_camera(name, self._cam_cfg[name])

    def collect_frames(self, frame_id: int, timeout: float = 5.0) -> dict[str, CameraFrame]:
        """Discard stale frames and require every camera to match world.tick()."""
        deadline = time.monotonic() + timeout
        frames = {}
        for name in self._names:
            while True:
                try:
                    frame = self._queues[name].get(timeout=max(0, deadline - time.monotonic()))
                except queue.Empty as exc:
                    raise TimeoutError(f"Camera {name} did not deliver frame {frame_id}") from exc
                if frame.frame < frame_id:
                    continue
                if frame.frame > frame_id:
                    raise RuntimeError(f"Camera {name} skipped frame {frame_id}: received {frame.frame}")
                frames[name] = frame
                break
        return frames

    def destroy(self) -> None:
        for actor in reversed(list(self.cameras.values())):
            try:
                actor.stop()
                if actor.is_alive:
                    actor.destroy()
            except Exception as exc:
                logger.debug("Could not destroy camera: %s", exc)
        self.cameras.clear()
        self._queues.clear()

    def _spawn_camera(self, name: str, params: dict) -> None:
        import carla

        params = params.copy()
        if name in ("front_wide", "front_tele"):
            box = self._vehicle.bounding_box
            params["z"] = max(params.get("z", 1.6), box.location.z + box.extent.z + 0.08)
        library = self._world.get_blueprint_library()
        sensor_type = "sensor.camera.rgb"
        if "kannala_brandt" in params:
            if self._renderer == "raytraced":
                sensor_type = "sensor.camera.rt_lens"
            elif library.filter("sensor.camera.rgb_fisheye"):
                sensor_type = "sensor.camera.rgb_fisheye"
        native_lens = sensor_type != "sensor.camera.rgb"
        mapping = lens_remap(params, self.resolution) if "kannala_brandt" in params and not native_lens else None
        render_fov = mapping[2] if mapping is not None else params.get("fov", 90)
        params["render_fov"] = render_fov
        params["projection"] = ("rt_lens_kannala_brandt" if sensor_type == "sensor.camera.rt_lens" else
                                "raster_fisheye_kannala_brandt" if native_lens else
                                "pinhole_remap_kannala_brandt" if mapping is not None else "pinhole")
        self._cam_cfg[name] = params
        bp = library.find(sensor_type)
        bp.set_attribute("image_size_x", str(self.resolution[0]))
        bp.set_attribute("image_size_y", str(self.resolution[1]))
        bp.set_attribute("fov", str(render_fov))
        if native_lens:
            bp.set_attribute("camera_model", "kannala_brandt")
            bp.set_attribute("fx", str(params["focal_length_px"] / 1920))
            bp.set_attribute("fy", str(params["focal_length_px"] / 1080))
            bp.set_attribute("cx", str(params["principal_point_px"][0] / 1920))
            bp.set_attribute("cy", str(params["principal_point_px"][1] / 1080))
            if sensor_type == "sensor.camera.rt_lens":
                bp.set_attribute("distortion_coeffs", ",".join(map(str, params["kannala_brandt"])))
                bp.set_attribute("samples_per_pixel", "1")
                bp.set_attribute("enable_denoiser", "false")
            else:
                for index, coefficient in enumerate(params["kannala_brandt"]):
                    bp.set_attribute(f"k{index}", str(coefficient))
                if name == "front_tele":
                    # A 90-degree cube face needs this density to resolve the tele crop.
                    params["face_size"] = math.ceil(2 * params["focal_length_px"] * max(
                        self.resolution[0] / 1920, self.resolution[1] / 1080))
                    bp.set_attribute("face_size", str(params["face_size"]))
        if sensor_type != "sensor.camera.rt_lens":
            bp.set_attribute("lens_k", "0.0")
            bp.set_attribute("lens_kcube", "0.0")
        bp.set_attribute("sensor_tick", "0.0")
        transform = carla.Transform(
            carla.Location(x=float(params.get("x", 1.5)),
                           y=float(params.get("y", 0)), z=float(params.get("z", 1.6))),
            carla.Rotation(pitch=float(params.get("pitch", 0)), yaw=float(params.get("yaw", 0)),
                           roll=float(params.get("roll", 0))),
        )
        sensor = self._world.spawn_actor(bp, transform, attach_to=self._vehicle)
        self.cameras[name] = sensor
        frames: queue.Queue = queue.Queue(maxsize=4)
        self._queues[name] = frames

        def on_image(image: Any) -> None:
            bgra = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)
            rgb = bgra[:, :, 2::-1].copy()
            if mapping is not None:
                rgb = remap_rgb(rgb, mapping[0], mapping[1])
            frame = CameraFrame(image.frame, round(image.timestamp * 1_000_000),
                                rgb)
            try:
                frames.put_nowait(frame)
            except queue.Full:
                # A preview may tick without collecting. Keep recent frames.
                try:
                    frames.get_nowait()
                except queue.Empty:
                    pass
                frames.put_nowait(frame)

        sensor.listen(on_image)
        logger.info("Camera %s: %s, %dx%d", name, params["projection"], *self.resolution)
