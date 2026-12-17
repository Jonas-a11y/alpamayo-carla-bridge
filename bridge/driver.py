"""Importable driving lifecycle and CLI for the synchronous CARLA bridge."""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .alpamayo_inference import MODEL_IDS, AlpamayoInference, AlpamayoOutput
from .camera_manager import CameraManager
from .carla_client import CarlaClient
from .detector import Detection, ObjectDetector, blocking_detection
from .ego_motion import EgoMotionTracker, EgoState
from .metrics import DriveMetrics
from .navigation import RouteNavigator
from .observation import ObservationBuffer
from .trajectory_controller import TrajectoryController, VehicleCommand
from .trajectory_selection import CandidateSelector
from .utils import load_config, setup_logging

logger = logging.getLogger(__name__)


@dataclass
class DriveStep:
    state: EgoState
    output: AlpamayoOutput
    command: VehicleCommand
    frames: dict[str, np.ndarray]
    control_trajectory: list[list[float]]
    nav_text: str = ""
    detections: list[Detection] | None = None
    safety_override: bool = False


class CarlaBridge:
    """Use as a context manager, then call step() for each model decision.

    Owns its spawned actors and restores the world's previous settings on exit.
    The simulator waits during inference; navigation text can change per step.
    """

    def __init__(self, config: dict[str, Any], recording_dir: str | Path = "recordings") -> None:
        carla_cfg = config.get("carla", {})
        if not carla_cfg.get("sync_mode", True) or carla_cfg.get("fixed_delta", 0.1) != 0.1:
            raise ValueError("The bridge requires synchronous CARLA ticks at fixed_delta=0.1")
        self.config = config
        self.inference = AlpamayoInference(config)
        self.observations = ObservationBuffer(self.inference.variant)
        self._nav_text = config.get("alpamayo", {}).get("nav_text", "")
        self._stop_on_collision = config.get("run", {}).get("stop_on_collision", False)
        if self.inference.variant == "edge" and (not isinstance(self._nav_text, str) or not self._nav_text.strip()):
            raise ValueError("Set alpamayo.nav_text to the intended navigation instruction")
        if self.inference.variant in ("r1", "super") and self._nav_text:
            raise ValueError("Remove alpamayo.nav_text for r1/super; this path does not use navigation")
        self._navigation_cfg = config.get("navigation", {})
        if self._navigation_cfg.get("route", False) and self.inference.variant in ("r1", "super"):
            raise ValueError("Disable navigation.route for r1/super; this path does not use navigation")
        self.navigator: RouteNavigator | None = None
        self.selector = CandidateSelector(config.get("alpamayo", {}).get("trajectory_selection", "closest_lateral"))
        detector_cfg = config.get("detector", {})
        self.detector = ObjectDetector(config) if detector_cfg.get("enabled", False) else None
        self._safety_monitor = self.detector is not None and detector_cfg.get("safety_monitor", False)
        self.metrics = DriveMetrics()
        self._map = None
        self.client = CarlaClient(config)
        self.controller = TrajectoryController(config)
        self._tracker = EgoMotionTracker(origin_x=config.get("vehicle", {}).get("rear_axle_x", 0.0))
        self._cameras = None
        self._recorder = None
        self._recording_dir = recording_dir
        self._started = False
        self._step = 0
        self._initial_velocity_active = False

    def start(self) -> CarlaBridge:
        if self._started:
            raise RuntimeError("Bridge already started")
        import carla

        try:
            self.observations = ObservationBuffer(self.inference.variant)
            self.controller.reset()
            self._step = 0
            self._recorder = None
            self.metrics = DriveMetrics()
            self.selector.reset()
            self.navigator = None
            logger.info("Preparing %s model…", self.inference.variant)
            self.inference.load()
            if self.detector is not None:
                self.detector.load()
            logger.info("Model ready; connecting to CARLA…")
            world = self.client.connect()
            self._map = world.get_map()
            vehicle = self.client.spawn_vehicle()
            vehicle.apply_control(carla.VehicleControl(brake=1.0))
            if self.client.initial_speed_kmh > 0:
                logger.info("Settling vehicle physics for 5 ticks before the moving start…")
                for _ in range(5):
                    self.client.tick()
                vehicle.apply_control(carla.VehicleControl())
                # CARLA constant velocity is local-space and reapplied before each physics tick.
                vehicle.enable_constant_velocity(carla.Vector3D(x=self.client.initial_speed_kmh / 3.6, y=0, z=0))
                self._initial_velocity_active = True
                logger.info("Holding initial forward speed %.1f km/h during history capture…", self.client.initial_speed_kmh)
            self._cameras = CameraManager(world, vehicle, self.config)
            self._cameras.spawn_all()
            self.client.attach_collision_sensor()
            self.client.attach_lane_invasion_sensor()
            # The first UE5 rt_lens tick can omit its image (CARLA issue #10230).
            # Initialise GPU capture before starting the frame-complete history.
            logger.info("Initialising camera rendering for 2 ticks before history capture…")
            for _ in range(2):
                self.client.tick()
            if self._navigation_cfg.get("route", False):
                self.navigator = RouteNavigator(self._map, length_m=self._navigation_cfg.get("route_length_m", 1000.0),
                                                seed=self._navigation_cfg.get("seed"))
                # Synchronous actors report their spawn pose only after a tick.
                self.navigator.plan(vehicle.get_transform().location)
                logger.info("Planned a %.0f m lane-graph route for turn-by-turn navigation",
                            self.navigator.length_m)
            logger.info("Collecting camera history…")
            while not self.observations.ready:
                _, state = self._capture()
            if self._initial_velocity_active:
                logger.info("Initial speed check: requested %.2f, measured %.2f km/h",
                            self.client.initial_speed_kmh, state.speed_kmh)
                if state.speed_kmh < self.client.initial_speed_kmh * 0.8:
                    raise RuntimeError(f"Initial speed not reached: requested {self.client.initial_speed_kmh:.2f}, "
                                       f"measured {state.speed_kmh:.2f} km/h after history capture")
            self.controller.configure_vehicle(vehicle)
            if self.config.get("recording", {}).get("enabled", True):
                from .recorder import Recorder

                self._recorder = Recorder(self.config, self._recording_dir)
                self._recorder.initialise(self.client.get_spawn_transform(), world.get_map().name)
            self._started = True
            logger.info("Bridge ready")
            return self
        except BaseException:
            self.close()
            raise

    def _capture(self) -> tuple[dict, EgoState]:
        frame_id = self.client.tick()
        snapshot = self.client.world.get_snapshot()
        if snapshot.frame != frame_id:
            raise RuntimeError("Another client advanced the world during capture")
        frames = self._cameras.collect_frames(frame_id)
        state = self._tracker.update(self.client.vehicle, snapshot)
        self.observations.append(frames, state)
        if self.client.crashed and self._stop_on_collision:
            raise RuntimeError("Collision detected; stopping the bridge")
        return frames, state

    def step(self, nav_text: str | None = None) -> DriveStep:
        if not self._started:
            raise RuntimeError("Call start() or use the bridge as a context manager")
        import carla

        try:
            frames, state = self._capture()
            if self._initial_velocity_active:
                self._release_initial_velocity()
                logger.info("Initial-speed hold released; model takes over at %.2f km/h", state.speed_kmh)
            route_text = self.navigator.update(state) if self.navigator is not None else None
            nav_text = nav_text if nav_text is not None else route_text or self._nav_text
            started = time.perf_counter()
            output = self.inference.predict(self.observations.sample(nav_text))
            inference_seconds = time.perf_counter() - started
            if len(output.candidates) > 1:
                output = output.choose(self.selector.select(output.candidates, state))
            control_trajectory = self.controller.prepare_trajectory(output.trajectory, state)
            model_command = command = self.controller.compute(control_trajectory, state.speed_kmh)
            detections, blocker = None, None
            if self.detector is not None:
                detections = self.detector.detect(frames[self.detector.camera].rgb)
                if self._safety_monitor:
                    blocker = blocking_detection(detections, control_trajectory, state.speed_kmh)
                if blocker is not None:
                    logger.warning("Safety monitor: %s %.1f m ahead on the planned path; emergency brake",
                                   blocker.label, blocker.ground_xy[0])
                    command = VehicleCommand(brake=1.0)
            if self.client.crashed and self._stop_on_collision:
                raise RuntimeError("Collision detected; stopping the bridge")
            self.client.vehicle.apply_control(carla.VehicleControl(**command.to_dict()))
            self._step += 1
            self._update_metrics(state, inference_seconds, blocker is not None)
            rgb = {name: frame.rgb for name, frame in frames.items()}
            if self._recorder is not None:
                extra = {"nav_text": nav_text, "inference_seconds": round(inference_seconds, 4),
                         "model_control": model_command.to_dict(), "safety_override": blocker is not None}
                if len(output.candidates) > 1:
                    extra.update(selected_candidate=output.selected, candidate_trajectories=output.candidates,
                                 candidate_reasoning=output.candidate_reasoning)
                if detections is not None:
                    extra["detections"] = [detection.to_dict() for detection in detections]
                self._recorder.save_step(self._step, rgb, output.trajectory, control_trajectory, output.reasoning,
                                         state.to_dict(), command.to_dict(), self.controller.desired_speed_kmh,
                                         self.controller.planned_acceleration_ms2, extra)
            return DriveStep(state, output, command, rgb, control_trajectory, nav_text, detections,
                             blocker is not None)
        except BaseException:
            self._release_initial_velocity()
            self.client.vehicle.apply_control(carla.VehicleControl(brake=1.0))
            raise

    def _drain_sensor_events(self) -> None:
        while self.client.collision_events:
            self.metrics.record_collision(*self.client.collision_events.pop(0))
        while self.client.lane_invasion_events:
            self.metrics.record_lane_invasion(self.client.lane_invasion_events.pop(0))

    def _update_metrics(self, state: EgoState, inference_seconds: float, intervention: bool) -> None:
        import carla

        vehicle = self.client.vehicle
        light = None
        if vehicle.is_at_traffic_light():
            light = (vehicle.get_traffic_light().id,
                     vehicle.get_traffic_light_state() == carla.TrafficLightState.Red)
        offroad = self._map.get_waypoint(vehicle.get_transform().location, project_to_road=False,
                                         lane_type=carla.LaneType.Driving) is None
        self._drain_sensor_events()
        self.metrics.update(state, inference_seconds=inference_seconds, traffic_light=light,
                            offroad=offroad, intervention=intervention)

    def metrics_summary(self) -> dict:
        """Leaderboard-style run metrics; sensor events are drained first."""
        self._drain_sensor_events()
        if self.navigator is None:
            return self.metrics.summary()
        return {**self.metrics.summary(self.navigator.completion), "route_replans": self.navigator.replans}

    def _release_initial_velocity(self) -> None:
        if self._initial_velocity_active:
            self.client.vehicle.disable_constant_velocity()
            self._initial_velocity_active = False

    @property
    def session_dir(self) -> Path | None:
        return self._recorder.session_dir if self._recorder is not None else None

    def close(self) -> None:
        try:
            self._release_initial_velocity()
            if self._recorder is not None:
                self._recorder.save_metrics(self.metrics_summary())
                self._recorder.finalise()
        finally:
            try:
                if self._cameras is not None:
                    self._cameras.destroy()
            finally:
                self.client.destroy()
                self._started = False

    def __enter__(self) -> CarlaBridge:
        return self.start()

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Alpamayo–CARLA driving bridge")
    parser.add_argument("--config", default="config.yaml", help="Path to the YAML configuration")
    parser.add_argument("--model", choices=tuple(MODEL_IDS), help="Select a variant; switching resets the checkpoint")
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--recording-dir", default="recordings")
    args = parser.parse_args()
    setup_logging()
    config = load_config(args.config, model=args.model)
    max_steps = args.max_steps if args.max_steps is not None else config.get("run", {}).get("max_steps", 60)
    if max_steps <= 0:
        parser.error("max-steps must be positive")
    bridge = CarlaBridge(config, args.recording_dir)
    try:
        with bridge:
            started = time.monotonic()
            for step in range(1, max_steps + 1):
                result = bridge.step()
                elapsed = time.monotonic() - started
                remaining = elapsed / step * (max_steps - step)
                logger.info("Step %d/%d (%.0f%%) | %.0fs elapsed, ETA ~%.0fs | speed=%.1f, target=%.1f km/h | steer=%.3f",
                            step, max_steps, step / max_steps * 100, elapsed, remaining,
                            result.state.speed_kmh, bridge.controller.desired_speed_kmh, result.command.steer)
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception:
        logger.exception("Driving failed")
        raise SystemExit(1)
    finally:
        if bridge.session_dir is not None and not args.no_video:
            data = bridge.session_dir / "data.jsonl"
            if data.exists() and data.stat().st_size:
                from .video_composer import VideoComposer

                VideoComposer(bridge.session_dir, config).compose()


if __name__ == "__main__":
    main()
