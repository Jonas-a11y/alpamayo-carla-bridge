import copy
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from bridge import AlpamayoOutput, CarlaBridge, load_config
from bridge.camera_manager import CameraManager
from bridge.carla_client import CarlaClient


class Actor:
    def __init__(self, kind, world):
        self.kind = kind
        self.world = world
        self.is_alive = True
        self.id = len(world.actors)
        self.listener = None
        self.controls = []
        self.location = SimpleNamespace(x=10, y=20, z=1)
        self.velocity = SimpleNamespace(x=0, y=0, z=0)
        self.constant_velocity = None
        self.bounding_box = SimpleNamespace(location=SimpleNamespace(z=0.8), extent=SimpleNamespace(z=0.8))

    def listen(self, callback):
        self.listener = callback

    def stop(self):
        self.listener = None

    def destroy(self):
        self.is_alive = False

    def get_transform(self):
        return SimpleNamespace(location=self.location, rotation=SimpleNamespace(yaw=90, pitch=0, roll=0))

    def get_velocity(self):
        return self.velocity

    def is_at_traffic_light(self):
        return False

    def get_physics_control(self):
        return SimpleNamespace(steering_curve=[SimpleNamespace(x=0, y=1)],
                               wheels=[SimpleNamespace(position=SimpleNamespace(x=x, y=0, z=35), max_steer_angle=angle)
                                       for x, angle in [(140, 70), (140, 70), (-140, 0), (-140, 0)]])

    def enable_constant_velocity(self, velocity):
        self.constant_velocity = velocity

    def disable_constant_velocity(self):
        self.constant_velocity = None

    def apply_control(self, control):
        self.controls.append(control)
        if control.brake > 0:
            self.velocity = SimpleNamespace(x=0, y=0, z=0)

    def emit(self, frame, timestamp=None):
        self.listener(SimpleNamespace(frame=frame, timestamp=frame/10 if timestamp is None else timestamp,
                                      height=4, width=6, raw_data=bytes([1, 2, 3, 255])*24))


class World:
    def __init__(self):
        self.frame = 0
        self.actors = []
        self.settings = SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None)

    def get_settings(self):
        return copy.copy(self.settings)

    def apply_settings(self, settings):
        self.settings = settings

    def get_map(self):
        return SimpleNamespace(name="TestTown", get_spawn_points=lambda: [
            SimpleNamespace(location=SimpleNamespace(x=0, y=0, z=0))],
            get_waypoint=lambda location, **kwargs: SimpleNamespace(is_junction=False))

    def get_blueprint_library(self):
        def find(kind):
            return SimpleNamespace(kind=kind, set_attribute=lambda key, value: None)
        return SimpleNamespace(find=find, filter=lambda pattern: [])

    def spawn_actor(self, blueprint, transform, **kwargs):
        actor = Actor(blueprint.kind, self)
        self.actors.append(actor)
        return actor

    def tick(self):
        self.frame += 1
        for actor in self.actors:
            if actor.kind.startswith("vehicle.") and actor.is_alive:
                if actor.constant_velocity is not None:
                    # This fixture's vehicle faces world +Y (yaw 90 degrees).
                    velocity = actor.constant_velocity
                    actor.velocity = SimpleNamespace(x=-velocity.y, y=velocity.x, z=velocity.z)
                actor.location.x += actor.velocity.x * 0.1
                actor.location.y += actor.velocity.y * 0.1
                actor.location.z += actor.velocity.z * 0.1
            if actor.kind == "sensor.camera.rgb" and actor.listener is not None:
                actor.emit(self.frame)
        return self.frame

    def get_snapshot(self):
        return SimpleNamespace(frame=self.frame, timestamp=SimpleNamespace(elapsed_seconds=self.frame/10))


@pytest.fixture
def simulation(monkeypatch):
    world = World()
    server = SimpleNamespace(set_timeout=lambda value: None, get_available_maps=lambda: [],
                             get_world=lambda: world)
    carla = SimpleNamespace(Client=lambda host, port: server,
        Location=lambda **kwargs: SimpleNamespace(**kwargs),
        Vector3D=lambda **kwargs: SimpleNamespace(**kwargs),
        Rotation=lambda **kwargs: SimpleNamespace(**kwargs),
        Transform=lambda *args: args,
        LaneType=SimpleNamespace(Driving=2), TrafficLightState=SimpleNamespace(Red="Red"),
        VehicleControl=lambda throttle=0, steer=0, brake=0: SimpleNamespace(
            throttle=throttle, steer=steer, brake=brake))
    monkeypatch.setitem(sys.modules, "carla", carla)
    config = load_config()
    config["cameras"]["resolution"] = [6, 4]
    config["recording"]["enabled"] = False
    config["navigation"]["route"] = False  # The fixture world has no lane graph.
    return config, world


@pytest.mark.parametrize("speed", [-1, 31, float("nan"), float("inf")])
def test_initial_speed_rejects_invalid_or_above_cap_values(simulation, speed):
    config, _ = simulation
    config["vehicle"]["initial_speed_kmh"] = speed
    with pytest.raises(ValueError, match="vehicle.initial_speed_kmh"):
        CarlaBridge(config)


def test_forward_initial_speed_populates_moving_history_and_model_can_brake(simulation, monkeypatch):
    config, world = simulation
    config["vehicle"]["initial_speed_kmh"] = 10
    bridge = CarlaBridge(config)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)

    def predict(sample):
        assert bridge.client.vehicle.constant_velocity is None
        history = sample["ego_history_xyz"][0]
        assert history[0, 0] < -4
        np.testing.assert_allclose(history[:, 1:], 0, atol=1e-6)
        return AlpamayoOutput([[0, 0]] * 64, "Stop")

    monkeypatch.setattr(bridge.inference, "predict", predict)
    with bridge:
        vehicle = bridge.client.vehicle
        np.testing.assert_allclose([vehicle.get_velocity().x, vehicle.get_velocity().y, vehicle.get_velocity().z],
                                   [0, 10 / 3.6, 0])
        assert vehicle.get_transform().location.y > 25
        result = bridge.step()
        assert result.state.speed_kmh == pytest.approx(10)
        assert result.command.throttle == 0 and result.command.brake > 0
        assert vehicle.constant_velocity is None
        assert vehicle.get_velocity().y == 0
    assert all(not actor.is_alive for actor in world.actors)


def test_failed_initial_speed_check_cleans_up_the_speed_hold(simulation, monkeypatch):
    config, world = simulation
    config["vehicle"]["initial_speed_kmh"] = 15
    monkeypatch.setattr(Actor, "enable_constant_velocity", lambda *args: None)
    bridge = CarlaBridge(config)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)
    with pytest.raises(RuntimeError, match="Initial speed not reached.*15.00.*0.00"):
        bridge.start()
    assert all(not actor.is_alive and actor.constant_velocity is None for actor in world.actors)
    assert not world.settings.synchronous_mode


def test_first_camera_can_miss_initial_render_without_padding_history(simulation, monkeypatch):
    config, world = simulation
    emit = Actor.emit
    dropped = []

    def first_image_missing(actor, frame, timestamp=None):
        if not dropped:
            dropped.append(frame)
            return
        emit(actor, frame, timestamp)

    monkeypatch.setattr(Actor, "emit", first_image_missing)
    bridge = CarlaBridge(config)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)
    monkeypatch.setattr(bridge.inference, "predict", lambda sample: AlpamayoOutput(
        [[i / 10, 0] for i in range(1, 65)], "Continue"))
    with bridge:
        result = bridge.step()
        assert dropped == [1]
        assert result.state.frame == 24
        assert result.state.timestamp_us == 2_400_000
        assert result.frames["front_left"].shape == (4, 6, 3)


@pytest.mark.parametrize("target", [None, "TestTown", "/Game/Carla/Maps/TestTown"])
def test_connect_reuses_current_world(simulation, target):
    config, world = simulation
    config["carla"]["world"] = target
    server = sys.modules["carla"].Client("localhost", 2000)
    server.get_available_maps = lambda: ["/Game/Carla/Maps/TestTown"]
    client = CarlaClient(config)
    assert client.connect() is world
    assert world.settings.synchronous_mode
    client.destroy()
    assert not world.settings.synchronous_mode


def test_connect_loads_a_different_requested_map_and_propagates_failure(simulation, monkeypatch):
    config, world = simulation
    config["carla"]["world"] = "Town03"
    requested_world = World()
    requested_world.get_map = lambda: SimpleNamespace(name="/Game/Carla/Maps/Town03")
    server = sys.modules["carla"].Client("localhost", 2000)
    server.get_available_maps = lambda: ["/Game/Carla/Maps/Town03"]

    def load_world(name):
        assert name == "Town03"
        return requested_world

    server.load_world = load_world
    client = CarlaClient(config)
    assert client.connect() is requested_world
    assert not world.settings.synchronous_mode
    client.destroy()

    def fail_load(name):
        raise RuntimeError("map load timed out")

    monkeypatch.setattr(server, "load_world", fail_load)
    with pytest.raises(RuntimeError, match="map load timed out"):
        client.connect()


def test_capture_discards_stale_frames_and_reports_missing_or_future_frames(simulation):
    config, world = simulation
    manager = CameraManager(world, Actor("vehicle.tesla.model3", world), config)
    manager.spawn_all()
    for sensor in manager.cameras.values():
        sensor.emit(1)
        sensor.emit(2)
    frames = manager.collect_frames(2)
    assert all(frame.frame == 2 and frame.timestamp_us == 200_000 for frame in frames.values())
    np.testing.assert_array_equal(frames["front_wide"].rgb[0, 0], [3, 2, 1])
    with pytest.raises(TimeoutError, match="did not deliver"):
        manager.collect_frames(3, timeout=0)
    for sensor in manager.cameras.values():
        sensor.emit(4)
    with pytest.raises(RuntimeError, match="skipped frame 3"):
        manager.collect_frames(3)
    manager.destroy()
    assert all(not actor.is_alive for actor in world.actors)


@pytest.mark.parametrize("renderer,sensor_type,projection", [
    ("raster", "sensor.camera.rgb_fisheye", "raster_fisheye_kannala_brandt"),
    ("raytraced", "sensor.camera.rt_lens", "rt_lens_kannala_brandt"),
])
def test_native_lens_uses_calibration_and_preserves_rendered_pixels(simulation, monkeypatch,
                                                                  renderer, sensor_type, projection):
    config, world = simulation
    config["carla"]["camera_renderer"] = renderer
    blueprint_attributes = []

    def find(kind):
        assert kind == sensor_type
        attributes = {}
        blueprint_attributes.append(attributes)
        return SimpleNamespace(kind=kind, set_attribute=lambda key, value: attributes.update({key: value}))

    monkeypatch.setattr(world, "get_blueprint_library", lambda: SimpleNamespace(
        filter=lambda _: [True], find=find))
    manager = CameraManager(world, Actor("vehicle.tesla.model3", world), config)
    manager.spawn_all()
    camera = config["cameras"]["front_wide"]
    attributes = blueprint_attributes[1]
    assert attributes["camera_model"] == "kannala_brandt"
    assert float(attributes["fx"]) == pytest.approx(camera["focal_length_px"] / 1920)
    assert float(attributes["fy"]) == pytest.approx(camera["focal_length_px"] / 1080)
    if renderer == "raytraced":
        assert list(map(float, attributes["distortion_coeffs"].split(","))) == camera["kannala_brandt"]
        assert attributes["enable_denoiser"] == "false"
    else:
        assert [float(attributes[f"k{index}"]) for index in range(4)] == camera["kannala_brandt"]
        assert attributes["lens_k"] == "0.0"
        assert "face_size" not in attributes
        assert blueprint_attributes[5]["face_size"] == "28"
        assert config["cameras"]["front_tele"]["face_size"] == 28
    assert camera["projection"] == projection
    assert camera["z"] >= 1.68
    pixels = np.arange(4 * 6 * 4, dtype=np.uint8).reshape(4, 6, 4)
    for sensor in manager.cameras.values():
        sensor.listener(SimpleNamespace(frame=1, timestamp=0.1, height=4, width=6, raw_data=pixels.tobytes()))
    frame = manager.collect_frames(1)["front_wide"]
    np.testing.assert_array_equal(frame.rgb, pixels[:, :, 2::-1])
    manager.destroy()


def test_bridge_warmup_step_failure_and_cleanup(simulation, monkeypatch):
    config, world = simulation
    bridge = CarlaBridge(config)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)

    def predict(sample):
        assert sample["image_frames"].shape == (22, 1, 3, 4, 6)
        assert sample["nav_text"] == ["Turn right in 30m"]
        return AlpamayoOutput([[i/10, 0] for i in range(1, 65)], "reasoning")

    monkeypatch.setattr(bridge.inference, "predict", predict)
    with bridge:
        assert world.frame == 23
        assert world.settings.synchronous_mode
        result = bridge.step("Turn right in 30m")
        assert result.state.frame == 24
        assert result.state.timestamp_us == 2_400_000
        np.testing.assert_allclose([result.state.x, result.state.y], [10, 18.6])
        assert result.command.throttle > 0
        assert len(result.frames) == 6
        vehicle = bridge.client.vehicle
        monkeypatch.setattr(bridge.inference, "predict", lambda sample: (_ for _ in ()).throw(RuntimeError("model failed")))
        with pytest.raises(RuntimeError, match="model failed"):
            bridge.step()
        assert vehicle.controls[-1].throttle == 0
        assert vehicle.controls[-1].brake == 1
    assert all(not actor.is_alive for actor in world.actors)
    assert world.settings.synchronous_mode is False
    assert world.settings.fixed_delta_seconds is None


def test_start_failure_also_destroys_partially_spawned_actors(simulation, monkeypatch):
    config, world = simulation
    del config["cameras"]["rear_left"]
    bridge = CarlaBridge(config)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)
    with pytest.raises(ValueError, match="Missing camera"):
        bridge.start()
    assert all(not actor.is_alive for actor in world.actors)
    assert world.settings.synchronous_mode is False


def test_bridge_rejects_incompatible_simulation_cadence(simulation):
    config, _ = simulation
    config["carla"]["fixed_delta"] = 0.05
    with pytest.raises(ValueError, match="fixed_delta"):
        CarlaBridge(config)


def test_recording_finalization_error_still_restores_world_and_destroys_actors(simulation, monkeypatch, tmp_path):
    from bridge.recorder import Recorder

    config, world = simulation
    config["recording"]["enabled"] = True
    bridge = CarlaBridge(config, recording_dir=tmp_path)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)
    original_finalise = Recorder.finalise

    def fail_finalise(recorder):
        original_finalise(recorder)
        raise OSError("recording flush failed")

    monkeypatch.setattr(Recorder, "finalise", fail_finalise)
    with pytest.raises(OSError, match="recording flush failed"):
        with bridge:
            pass
    assert all(not actor.is_alive for actor in world.actors)
    assert world.settings.synchronous_mode is False
    assert world.settings.fixed_delta_seconds is None


@pytest.mark.parametrize("stop", [False, True])
@pytest.mark.parametrize("during_inference", [False, True])
def test_collision_policy_keeps_detection_and_controls_continuation(
        simulation, monkeypatch, tmp_path, caplog, stop, during_inference):
    config, world = simulation
    config["run"]["stop_on_collision"] = stop
    config["recording"]["enabled"] = True
    bridge = CarlaBridge(config, tmp_path)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)

    def collide():
        bridge.client.collision_sensor.listener(SimpleNamespace(
            frame=world.frame, other_actor=SimpleNamespace(type_id="vehicle.test", id=42)))

    def predict(_):
        if during_inference:
            collide()
        return AlpamayoOutput([[index / 10, 0] for index in range(1, 65)], "Continue")

    monkeypatch.setattr(bridge.inference, "predict", predict)
    with bridge:
        vehicle = bridge.client.vehicle
        if not during_inference:
            collide()
        if stop:
            with pytest.raises(RuntimeError, match="Collision"):
                bridge.step()
            assert vehicle.controls[-1].brake == 1
        else:
            first, second = bridge.step(), bridge.step()
            assert second.state.frame == first.state.frame + 1
            assert bridge.client.vehicle is vehicle
            assert vehicle.controls[-1].throttle == pytest.approx(second.command.throttle)
            assert second.command.throttle > 0
            records = (bridge.session_dir / "data.jsonl").read_text().splitlines()
            assert [json.loads(line)["step"] for line in records] == [1, 2]
        assert bridge.client.crashed is True
    assert "COLLISION with vehicle.test" in caplog.text
    assert all(not actor.is_alive for actor in world.actors)
    assert world.settings.synchronous_mode is False


def test_cli_creates_partial_video_after_inference_error(simulation, monkeypatch, tmp_path):
    from bridge import driver
    from bridge.video_composer import VideoComposer

    config, _ = simulation
    config["recording"]["enabled"] = True
    monkeypatch.setattr(driver, "load_config", lambda *args, **kwargs: config)
    monkeypatch.setattr(driver.AlpamayoInference, "load", lambda _: None)
    predictions = iter([AlpamayoOutput([[index / 10, 0] for index in range(1, 65)], "Continue")])

    def predict(*args):
        try:
            return next(predictions)
        except StopIteration:
            raise RuntimeError("inference failed")

    def compose(composer):
        sessions = list(tmp_path.glob("*/data.jsonl"))
        assert len(sessions) == 1
        assert len(sessions[0].read_text().splitlines()) == 1
        (tmp_path / "recovered.mp4").touch()

    monkeypatch.setattr(driver.AlpamayoInference, "predict", predict)
    monkeypatch.setattr(VideoComposer, "compose", compose)
    monkeypatch.setattr(sys, "argv", ["bridge", "--max-steps", "2", "--recording-dir", str(tmp_path)])
    with pytest.raises(SystemExit) as error:
        driver.main()
    assert error.value.code == 1
    assert (tmp_path / "recovered.mp4").exists()


def test_restart_after_collision_uses_a_fresh_session_without_stale_recording(simulation, monkeypatch, tmp_path):
    config, world = simulation
    config["recording"]["enabled"] = True
    config["run"]["stop_on_collision"] = True
    bridge = CarlaBridge(config, tmp_path)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)
    monkeypatch.setattr(bridge.inference, "predict", lambda sample: AlpamayoOutput(
        [[i/10, 0] for i in range(1, 65)], "reasoning"))
    with bridge:
        first = bridge.step()
        assert bridge.session_dir is not None
        recorded = json.loads((bridge.session_dir / "data.jsonl").read_text())
        assert recorded["desired_speed_kmh"] == pytest.approx(3.6)
        assert recorded["planned_acceleration_ms2"] == pytest.approx(0)
        assert recorded["ego_state"]["speed_kmh"] == 0
        assert recorded["control"]["throttle"] == first.command.to_dict()["throttle"]
        bridge.client.crashed = True
        with pytest.raises(RuntimeError, match="Collision"):
            bridge.step()
    config["recording"]["enabled"] = False
    with bridge:
        second = bridge.step()
        assert second.state.timestamp_us > first.state.timestamp_us
        assert bridge.session_dir is None
        assert bridge.client.crashed is False
    assert all(not actor.is_alive for actor in world.actors)
    assert world.settings.synchronous_mode is False


@pytest.mark.parametrize("smoothing", [False, True])
def test_drive_controls_and_records_the_selected_smoothed_path(simulation, monkeypatch, tmp_path, smoothing):
    config, _ = simulation
    config["controller"]["trajectory_smoothing"] = smoothing
    config["recording"]["enabled"] = True
    bridge = CarlaBridge(config, tmp_path)
    plans = [[[speed / 3.6 * step / 10, step / 100] for step in range(1, 65)] for speed in (20, 10)]
    predictions = iter(plans)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)
    monkeypatch.setattr(bridge.inference, "predict", lambda _: AlpamayoOutput(next(predictions), "Continue"))
    with bridge:
        bridge.step()
        second = bridge.step()
        records = [json.loads(line) for line in (bridge.session_dir / "data.jsonl").read_text().splitlines()]
        assert second.output.trajectory == plans[1]
        assert records[1]["predicted_trajectory"] == plans[1]
        assert records[1]["control_trajectory"] == second.control_trajectory
        assert (second.control_trajectory != plans[1]) is smoothing
        assert records[1]["desired_speed_kmh"] == bridge.controller.desired_speed_kmh
        segment_speed = np.linalg.norm(np.diff(second.control_trajectory[:10], axis=0, prepend=[[0, 0]]), axis=1).mean() * 36
        assert bridge.controller.desired_speed_kmh == pytest.approx(segment_speed)
        assert records[1]["control"] == second.command.to_dict()


@pytest.mark.parametrize("monitor", [False, True])
def test_detector_records_teacher_fields_and_optional_safety_brake(simulation, monkeypatch, tmp_path, monitor):
    from bridge.detector import Detection, ObjectDetector

    config, _ = simulation
    config["recording"]["enabled"] = True
    config["detector"] = {"enabled": True, "safety_monitor": monitor}
    bridge = CarlaBridge(config, tmp_path)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)
    monkeypatch.setattr(ObjectDetector, "load", lambda self: None)
    car = Detection("car", 0.9, [1, 1, 3, 3], [2.0, 0.0])
    seen = []
    monkeypatch.setattr(ObjectDetector, "detect", lambda self, rgb: seen.append(rgb.shape) or [car])
    monkeypatch.setattr(bridge.inference, "predict", lambda sample: AlpamayoOutput(
        [[i / 10, 0] for i in range(1, 65)], "Continue"))
    with bridge:
        result = bridge.step()
        record = json.loads((bridge.session_dir / "data.jsonl").read_text())
    assert seen == [(4, 6, 3)]
    assert record["detections"] == [car.to_dict()]
    assert record["nav_text"] == "Continue straight"
    assert record["inference_seconds"] >= 0
    assert record["model_control"]["throttle"] > 0
    assert record["safety_override"] is monitor
    assert (result.command.brake == 1 and result.command.throttle == 0) is monitor
    assert record["control"] == result.command.to_dict()


def test_metrics_summarise_collisions_lane_invasions_and_are_saved_on_close(simulation, monkeypatch, tmp_path):
    config, world = simulation
    config["recording"]["enabled"] = True
    bridge = CarlaBridge(config, tmp_path)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)
    monkeypatch.setattr(bridge.inference, "predict", lambda sample: AlpamayoOutput(
        [[i / 10, 0] for i in range(1, 65)], "Continue"))
    with bridge:
        sensors = {actor.kind: actor for actor in world.actors}
        sensors["sensor.other.collision"].listener(SimpleNamespace(
            frame=world.frame, other_actor=SimpleNamespace(type_id="walker.pedestrian.0001", id=7)))
        sensors["sensor.other.lane_invasion"].listener(SimpleNamespace(
            crossed_lane_markings=[SimpleNamespace(type="SolidSolid")]))
        bridge.step()
        bridge.step()
        session = bridge.session_dir
    metrics = json.loads((session / "metrics.json").read_text())
    assert metrics["steps"] == 2
    assert metrics["collisions"]["pedestrian"] == 1
    assert metrics["lane_invasions"] == 1 and metrics["solid_line_crossings"] == 1
    assert metrics["infraction_penalty"] == pytest.approx(1 / 2)


def test_route_navigation_and_candidate_selection_feed_the_model_and_teacher_record(simulation, monkeypatch, tmp_path):
    from test_navigation import Lane, Waypoint

    config, world = simulation
    config["recording"]["enabled"] = True
    config["navigation"] = {"route": True, "route_length_m": 100, "seed": 1}
    config["vehicle"]["initial_speed_kmh"] = 10   # history capture drives about 6 m along the route
    lane = Lane([[10, 0], [10, 1000]])   # the fixture vehicle faces world +Y at x=10
    road = world.get_map()
    road.get_waypoint = lambda location, **kwargs: Waypoint(lane, max(0.0, location.y))
    world.get_map = lambda: road
    bridge = CarlaBridge(config, tmp_path)
    monkeypatch.setattr(bridge.inference, "load", lambda: None)
    plans = [[[i / 10, 0] for i in range(1, 65)], [[i / 10, i / 100] for i in range(1, 65)]]
    seen = []

    def predict(sample):
        seen.append(sample["nav_text"])
        return AlpamayoOutput(plans[0], "a", plans, ["a", "b"])

    monkeypatch.setattr(bridge.inference, "predict", predict)
    monkeypatch.setattr(bridge.selector, "select", lambda candidates, state: 1)
    with bridge:
        result = bridge.step()
        record = json.loads((bridge.session_dir / "data.jsonl").read_text())
        session = bridge.session_dir
    assert seen == [["Continue straight"]]
    assert result.output.trajectory == plans[1] and result.output.reasoning == "b"
    assert record["predicted_trajectory"] == plans[1] and record["selected_candidate"] == 1
    assert record["candidate_trajectories"] == plans and record["candidate_reasoning"] == ["a", "b"]
    metrics = json.loads((session / "metrics.json").read_text())
    assert 0 < metrics["route_completion"] < 1 and metrics["route_replans"] == 0


def test_route_navigation_is_rejected_for_variants_without_navigation(simulation):
    config, _ = simulation
    config["alpamayo"] = {"variant": "super"}
    config["navigation"] = {"route": True}
    with pytest.raises(ValueError, match="navigation.route"):
        CarlaBridge(config)
