import ast
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import tarfile
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
import pytest

from bridge import load_config
from bridge.detector import Detection
from bridge.video_composer import project_trajectory


@pytest.fixture
def notebook():
    path = Path(__file__).parents[1] / "notebooks/alpamayo_colab.ipynb"
    return {cell["id"]: ast.parse("".join(cell["source"]))
            for cell in json.loads(path.read_text())["cells"] if cell["cell_type"] == "code"}


def embedded_script(cell, name):
    return next(ast.literal_eval(node.value) for node in cell.body
                if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == name for target in node.targets))


@pytest.fixture
def runner(notebook, tmp_path):
    helper = next(node for node in notebook["setup"].body
                  if isinstance(node, ast.FunctionDef) and node.name == "run_check")
    scope = dict(os=os, subprocess=subprocess, time=time, REPORT=tmp_path,
                 RESULTS={}, HF_TOKEN="test-token")
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "<Colab run_check>", "exec"), scope)
    return scope


def test_gpu_worker_imports_with_colab_backend(notebook, runner, monkeypatch, tmp_path):
    monkeypatch.setenv("MPLBACKEND", "module://missing_colab_kernel_backend")
    env = os.environ.copy()
    env["HF_TOKEN"] = runner["HF_TOKEN"]
    # Run the real worker imports, stopping before dataset/weight loading.
    imports = embedded_script(notebook["inference"], "GPU_SMOKE").split("root =", 1)[0]
    result = runner["run_check"]("gpu-imports", [sys.executable, "-c", imports +
        "\nimport os; assert os.environ['HF_TOKEN'] == 'test-token'; print(os.environ['HF_TOKEN'])"],
        env=env, required=False)
    assert result.returncode == 0, result.stderr
    assert runner["RESULTS"]["gpu-imports"]["status"] == "PASSED"
    assert env["MPLBACKEND"] == os.environ["MPLBACKEND"]
    log = (tmp_path / "gpu-imports.log").read_text()
    assert "test-token" not in log and "[redacted]" in log


def test_live_preview_updates_one_image_and_keeps_progress_logs(runner, monkeypatch, tmp_path):
    displayed, messages = [], []
    preview = SimpleNamespace(value=b'')
    log_view = SimpleNamespace(append_stdout=messages.append)
    monkeypatch.setitem(sys.modules, "ipywidgets", SimpleNamespace(
        Image=lambda **kwargs: preview, Output=lambda **kwargs: log_view,
        VBox=lambda children: children, Layout=lambda **kwargs: kwargs))
    monkeypatch.setitem(sys.modules, "IPython.display", SimpleNamespace(display=displayed.append))
    runner["LIVE_PREVIEW"] = True
    script = """
import sys,time
from pathlib import Path
from PIL import Image
report = Path(sys.argv[1])
for frame,color in ((1,60),(2,140)):
    temporary = report / 'carla-live.tmp.jpg'
    Image.new('RGB',(8,5),(color,110,160)).save(temporary,'JPEG',quality=95)
    temporary.replace(report / 'carla-live.jpg')
    print(f'[Live] Frame {frame}',flush=True)
    print(f'Schritt {frame}/2 abgeschlossen',flush=True)
    time.sleep(0.05)
"""
    result = runner["run_check"]("carla-drive", [sys.executable, "-c", script, str(tmp_path)])
    assert result.returncode == 0
    assert displayed == [[preview, log_view]]
    pixel = Image.open(io.BytesIO(preview.value)).getpixel((0, 0))
    assert all(abs(actual - expected) < 5 for actual, expected in zip(pixel, (140, 110, 160)))
    assert 'Schritt 2/2 abgeschlossen' in ''.join(messages)
    assert '[carla-drive] PASSED' in ''.join(messages)
    assert '[Live] Frame 2' in (tmp_path / 'carla-drive.log').read_text()


def test_drive_video_contains_changing_camera_frames_and_path(notebook, runner, tmp_path):
    # Synthetic test fixtures exercise encoding, without claiming model/drive evidence.
    frames = 30
    xy = np.column_stack((np.linspace(0.1, 32, 64), np.linspace(0, 3, 64))).tolist()
    session = tmp_path / "recordings/test"
    (session / "frames").mkdir(parents=True)
    config = load_config(Path(__file__).parents[1] / "config.yaml")
    (session / "metadata.json").write_text(json.dumps({"config": config}))
    records = []
    for step in range(1, frames + 1):
        image = Image.new("RGB", (320, 180), (60 + step * 3, 110, 160))
        for camera in ("front_left", "front_wide", "front_right", "front_tele"):
            image.save(session / "frames" / f"step_{step:04d}_{camera}.jpg")
        records.append(json.dumps({"step": step, "predicted_trajectory": [[0, 0]] * 64,
                                   "control_trajectory": xy,
                                   "actual_position": [step, 0], "reasoning_trace": "Test fixture"}))
    (session / "data.jsonl").write_text("\n".join(records))
    (tmp_path / "carla.json").write_text(json.dumps({"steps": frames, "session": "recordings/test"}))
    script = embedded_script(notebook["video"], "VIDEO_RENDER")
    runner["run_check"]("video-render", [sys.executable, "-c", script, str(tmp_path), "PASSED"])
    output = tmp_path / "carla-drive.mp4"
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=codec_name,pix_fmt,nb_frames,duration,width,height",
        "-of", "json", str(output)], text=True)
    stream = json.loads(probe)["streams"][0]
    assert stream["codec_name"] == "h264" and stream["pix_fmt"] == "yuv420p"
    assert (stream["width"], stream["height"]) == (1280, 720)
    assert int(stream["nb_frames"]) == frames
    assert float(stream["duration"]) == pytest.approx(frames / 10, abs=0.01)
    info = json.loads((tmp_path / "video.json").read_text())
    assert info["source"] == "carla"
    assert info["seconds"] == frames / 10
    decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(output),
        "-vf", f"select='eq(n,0)+eq(n,{frames - 1})'", "-vsync", "0",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    first, last = np.frombuffer(decoded, dtype=np.uint8).reshape(2, 720, 1280, 3)
    # A patch away from labels/path changes with the saved camera frames.
    assert abs(int(last[100, 320, 0]) - int(first[100, 320, 0])) > 60
    camera_views = last[:480]
    cyan = ((camera_views[:, :, 0] < 90) & (camera_views[:, :, 1] > 180)
            & (camera_views[:, :, 2] > 180))
    assert cyan.sum() > 20  # The projected path survives H.264 encoding.


def test_projection_respects_camera_pose_left_axis_and_rear_axle():
    camera = {"fov": 90, "x": 1, "y": 0, "z": 1, "pitch": 0, "yaw": 0}
    pixels = project_trajectory([[10, 0], [10, 2], [0, 0]], camera, (200, 100), -1)
    assert pixels[0] == pytest.approx((100, 62.5))
    assert pixels[1] == pytest.approx((75, 62.5))  # Left stays left on screen.
    assert pixels[2] is None
    camera.update(yaw=90, x=0)
    assert project_trajectory([[0, -10]], camera, (200, 100), 0)[0] == pytest.approx((100, 60))
    camera.update(yaw=0, pitch=-45, x=1)
    assert project_trajectory([[2, 0]], camera, (200, 100), 0)[0] == pytest.approx((100, 50))


def test_tele_overlay_omits_folded_and_offscreen_lens_rays():
    from bridge.camera_geometry import project_camera

    camera = load_config(Path(__file__).parents[1] / "config.yaml")["cameras"]["front_tele"]
    camera.update(x=0, y=0, z=0, pitch=0, yaw=0, roll=0)
    trajectory = [[10, 10 * np.tan(np.radians(angle))] for angle in (5, 20, 31.9)]
    # The uncalibrated polynomial branch maps a 31.9-degree ray back into the tele image.
    raw = project_camera(np.array([[10, -trajectory[-1][1], 0]]), camera, (640, 360))[0]
    assert 0 <= raw[0] < 640 and 0 <= raw[1] < 360
    pixels = project_trajectory(trajectory, camera, (640, 360), 0)
    assert pixels[0] is not None
    assert pixels[1:] == [None, None]


def test_video_keeps_stationary_ego_fixed_and_camera_shapes_undistorted(notebook, runner, tmp_path):
    session = tmp_path / "recordings/stationary"
    (session / "frames").mkdir(parents=True)
    image = Image.new("RGB", (100, 100), (30, 40, 50))
    ImageDraw.Draw(image).ellipse((25, 25, 75, 75), fill="white")
    rows = []
    for step, scale in ((1, 0.1), (2, 0.5)):
        for camera in ("front_left", "front_wide", "front_right", "front_tele"):
            image.save(session / "frames" / f"step_{step:04d}_{camera}.jpg")
        rows.append(json.dumps({"step": step, "actual_position": [10, 20],
            "ego_state": {"x": 10, "y": 20, "timestamp_us": step * 100_000},
            "predicted_trajectory": [[i * scale, 0 if step == 1 else i * 0.1] for i in range(1, 65)]}))
    (session / "data.jsonl").write_text("\n".join(rows))
    (tmp_path / "carla.json").write_text(json.dumps({"steps": 2, "session": "recordings/stationary"}))
    runner["run_check"]("video-render", [sys.executable, "-c",
        embedded_script(notebook["video"], "VIDEO_RENDER"), str(tmp_path), "PASSED"])
    decoded = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(tmp_path / "carla-drive.mp4"),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"])
    frames = np.frombuffer(decoded, dtype=np.uint8).reshape(2, 720, 1280, 3)
    centers = []
    for frame in frames:
        bev = frame[480:656, :448]
        green = (bev[:, :, 0] < 110) & (bev[:, :, 1] > 160) & (bev[:, :, 2] < 110)
        centers.append(np.argwhere(green).mean(axis=0))
    np.testing.assert_allclose(centers[0], centers[1], atol=2)
    right_camera = frames[0, 240:480, 640:]
    white = np.argwhere((right_camera > 240).all(axis=2))
    height, width = np.ptp(white, axis=0)
    assert width / height == pytest.approx(1, abs=0.05)


@pytest.mark.parametrize("worker_killed", [False, True])
def test_failed_drive_renders_saved_frames_and_marks_partial_video(
        notebook, runner, monkeypatch, tmp_path, worker_killed):
    session = tmp_path / "recordings/partial"
    (session / "frames").mkdir(parents=True)
    (session / "metadata.json").write_text(json.dumps({"config": {"run": {"max_steps": 50}}}))
    rows = []
    for step in (1, 2):
        image = Image.new("RGB", (64, 36), (60 + step * 40, 110, 160))
        for camera in ("front_left", "front_wide", "front_right", "front_tele"):
            image.save(session / "frames" / f"step_{step:04d}_{camera}.jpg")
        rows.append(json.dumps({"step": step, "actual_position": [step, 0],
                               "predicted_trajectory": [[step, 0]]}))
    tail = '{"step": 3,' if worker_killed else ''
    (session / "data.jsonl").write_text("\n".join(rows) + "\n" + tail)
    if not worker_killed:
        (tmp_path / "carla.json").write_text(json.dumps({"status": "FAILED", "steps": 1,
            "planned_steps": 50, "session": "recordings/partial"}))
    displayed = []
    monkeypatch.setitem(sys.modules, "IPython.display", SimpleNamespace(
        Video=lambda path, **kwargs: path, display=displayed.append))
    runner.update(RENDER_VIDEO=True, SELECTED_PYTHON=sys.executable,
                  RESULTS={"carla-drive": {"status": "FAILED"}})
    exec(compile(notebook["video"], "<Colab partial video>", "exec"), runner)
    assert runner["RESULTS"]["carla-drive"]["status"] == "FAILED"
    assert runner["RESULTS"]["video-render"]["status"] == "PASSED"
    info = json.loads((tmp_path / "video.json").read_text())
    assert info["partial"] is True and info["drive_status"] == "FAILED"
    assert (info["frames"], info["planned_steps"], info["seconds"]) == (2, 50, 0.2)
    assert displayed == [str(tmp_path / "carla-drive.mp4")]
    probe = subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames", "-of", "json", displayed[0]], text=True)
    assert int(json.loads(probe)["streams"][0]["nb_frames"]) == 2


def test_video_rejects_corrupt_completed_records(tmp_path):
    from bridge.video_composer import VideoComposer

    (tmp_path / "data.jsonl").write_text('{"step": 1}\ninvalid\n{"step": 3}\n')
    with pytest.raises(json.JSONDecodeError):
        VideoComposer(tmp_path).load_records()


def test_interrupted_drive_cell_preserves_failed_status_for_video(notebook, tmp_path):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    scope = dict(ROOT=tmp_path, REPORT=tmp_path, RESULTS={},
                 RUN_CARLA_DRIVE=True, GPU_READY=True, START_CARLA_IN_COLAB=False,
                 SELECTED_PYTHON=sys.executable, AUTH_ENV={}, run_check=interrupt)
    exec(compile(notebook["carla"], "<Colab interrupted drive>", "exec"), scope)
    assert scope["RESULTS"]["carla-drive"]["status"] == "FAILED"
    assert scope["RESULTS"]["carla-drive"]["reason"] == "Vom Nutzer abgebrochen"


def test_failed_drive_does_not_render_a_snapshot_video(notebook, runner, tmp_path):
    runner.update(RENDER_VIDEO=True, SELECTED_PYTHON=sys.executable,
                  RESULTS={"carla-drive": {"status": "FAILED"}, "gpu-inference": {"status": "PASSED"}})
    exec(compile(notebook["video"], "<Colab video>", "exec"), runner)
    assert runner["RESULTS"]["video-render"]["status"] == "SKIPPED"
    assert "CARLA" in runner["RESULTS"]["video-render"]["reason"]
    assert not list(tmp_path.glob("*.mp4"))


def test_headless_vulkan_uses_cached_egl_driver(notebook, tmp_path, monkeypatch):
    driver = "580.82.07"
    graphics = tmp_path / f"nvidia-graphics-{driver}"
    graphics.mkdir()
    (graphics / f"libEGL_nvidia.so.{driver}").touch()
    (graphics / "nvidia_icd.json").write_text(json.dumps({"ICD": {"api_version": "1.4.312"}}))
    home = tmp_path / "user"
    home.mkdir()
    user = SimpleNamespace(pw_dir=str(home), pw_uid=os.getuid(), pw_gid=os.getgid(), pw_name="carla-test")
    monkeypatch.setattr(os, "chown", lambda *args: None)

    def run(command, **kwargs):
        if "vulkaninfo" in command:
            icd = json.loads(Path(kwargs["env"]["VK_ICD_FILENAMES"]).read_text())
            assert icd["ICD"]["library_path"] == str(graphics / f"libEGL_nvidia.so.{driver}")
            assert icd["ICD"]["api_version"] == "1.4.312"
            return subprocess.CompletedProcess(command, 0, "deviceName = NVIDIA L4", "")
        return subprocess.CompletedProcess(command, 0, "NVIDIA L4", "")

    tree = ast.parse(embedded_script(notebook["carla"], "CARLA_LOCAL"))
    preparation = next(node for node in tree.body if isinstance(node, ast.Try)).body
    end = next(i for i, node in enumerate(preparation) if isinstance(node, ast.Try)
               and any(getattr(handler.type, "id", "") == "OSError" for handler in node.handlers))
    scope = dict(Path=Path, json=json, os=os, root=tmp_path, report=tmp_path, info={},
                 install_runtime_packages=lambda: None,
                 pwd=SimpleNamespace(getpwnam=lambda _: user),
                 ctypes=SimpleNamespace(util=SimpleNamespace(find_library=lambda _: None)),
                 subprocess=SimpleNamespace(run=run, check_output=lambda *args, **kwargs: driver))
    exec(compile(ast.Module(body=preparation[:end], type_ignores=[]), "<Colab Vulkan preparation>", "exec"), scope)
    assert scope["info"]["vulkan_icd"].endswith(f"libEGL_nvidia.so.{driver}")


@pytest.mark.parametrize("mode", ["installed", "missing", "timeout"])
def test_runtime_packages_repair_ubuntu_sources_and_skip_installed_packages(notebook, tmp_path, mode):
    script = embedded_script(notebook["carla"], "CARLA_LOCAL")
    helper = next(node for node in ast.parse(script).body
                  if isinstance(node, ast.FunctionDef) and node.name == "install_runtime_packages")
    apt = tmp_path / "apt"
    (apt / "sources.list.d").mkdir(parents=True)
    legacy = apt / "sources.list"
    legacy.write_text("deb http://archive.ubuntu.com/ubuntu noble main\n")
    deb822 = apt / "sources.list.d/ubuntu.sources"
    deb822.write_text("Types: deb\nURIs: http://security.ubuntu.com/ubuntu\nSuites: noble-security\n")
    third_party = apt / "sources.list.d/other.list"
    third_party.write_text("deb http://example.org/packages stable main\n")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[0] == "dpkg-query":
            installed = mode == "installed" or command[-1] != "vulkan-tools"
            return subprocess.CompletedProcess(command, 0 if installed else 1,
                                               "install ok installed" if installed else "", "")
        assert "https://archive.ubuntu.com/ubuntu" in legacy.read_text()
        assert "https://security.ubuntu.com/ubuntu" in deb822.read_text()
        assert kwargs["check"] is True and kwargs["timeout"] <= 180
        assert "Acquire::https::Timeout=20" in command
        if mode == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        return subprocess.CompletedProcess(command, 0, "", "")

    scope = dict(Path=lambda _: apt, subprocess=SimpleNamespace(run=run))
    exec(compile(ast.Module(body=[helper], type_ignores=[]), "<Colab system packages>", "exec"), scope)
    if mode == "timeout":
        with pytest.raises(subprocess.TimeoutExpired):
            scope["install_runtime_packages"]()
    else:
        scope["install_runtime_packages"]()
    apt_calls = [command for command in calls if command[0] == "apt-get"]
    if mode == "installed":
        assert not apt_calls
        assert "http://archive.ubuntu.com/ubuntu" in legacy.read_text()
    elif mode == "missing":
        assert len(apt_calls) == 2
        assert apt_calls[-1][-4:] == ["install", "-y", "-qq", "vulkan-tools"]
    else:
        assert len(apt_calls) == 1
    assert "http://example.org/packages" in third_party.read_text()
    if mode != "installed":
        assert "http://archive.ubuntu.com/ubuntu" in (apt / "sources.list.carla-backup").read_text()


@pytest.mark.parametrize("free_gb,allowed", [(220, True), (20, False)])
def test_carla_package_disk_budget_allows_model_cache_and_rejects_real_shortage(notebook, tmp_path, free_gb, allowed):
    script = embedded_script(notebook["carla"], "CARLA_LOCAL")
    installation = next(node for node in ast.walk(ast.parse(script))
        if isinstance(node, ast.If) and any(isinstance(value, ast.Constant) and value.value == '.installed'
                                           for value in ast.walk(node.test)))
    server = tmp_path / 'carla-1.0'
    info = {}
    payload = b'#!/bin/sh\n'

    def download(url, path):
        with tarfile.open(path, 'w:gz') as archive:
            member = tarfile.TarInfo('Carla-1.0-Linux-Shipping/CarlaUnreal.sh')
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0) if command[0] == 'chown' else subprocess.run(command, **kwargs)

    scope = dict(root=tmp_path, server=server, version='1.0', info=info, download=download,
        shutil=SimpleNamespace(disk_usage=lambda _: SimpleNamespace(free=free_gb * 1e9)),
        subprocess=SimpleNamespace(run=run), user=SimpleNamespace(pw_uid=os.getuid(), pw_gid=os.getgid()))
    code = compile(ast.Module(body=[installation], type_ignores=[]), '<CARLA package install>', 'exec')
    if allowed:
        exec(code, scope)
        assert (server / 'Carla-1.0-Linux-Shipping/CarlaUnreal.sh').read_bytes() == payload
        assert (server / '.installed').exists()
        assert not (tmp_path / 'CARLA_1.0.tar.gz').exists()
        assert info['free_disk_after_install_gb'] == free_gb
    else:
        with pytest.raises(RuntimeError, match='only 20.0 GB free after model downloads'):
            exec(code, scope)
        assert not server.exists()
        assert not list(tmp_path.glob('CARLA_1.0.*'))
    assert info['required_install_disk_gb'] == 40 and info['free_disk_before_install_gb'] == free_gb


@pytest.mark.parametrize("version,failure,prediction",
    [("0.9.16", failure, None) for failure in ("dependencies", "engine", "drive", None)] +
    [("1.0", failure, None) for failure in (None, "version", "rig", "memory")] + [
        ("1.0", None, {"variant": "edge", "peak_allocated_gb": 6.179737088}),
        ("1.0", "memory", {"variant": "edge", "peak_allocated_gb": 9}),
        ("1.0", "memory", {"variant": "edge", "peak_allocated_gb": 6.179737088, "peak_reserved_gb": 9}),
        ("1.0", "memory", {"variant": "r1", "peak_allocated_gb": 6.179737088}),
    ])
def test_local_start_matches_client_to_package_and_preserves_failure_logs(notebook, tmp_path, monkeypatch, version, failure, prediction):
    report = tmp_path / "report"
    report.mkdir()
    if prediction is not None:
        (report / "prediction.json").write_text(json.dumps(prediction))
    home = tmp_path / "home"
    home.mkdir()
    driver = "580.82.07"
    graphics = tmp_path / f"nvidia-graphics-{driver}"
    graphics.mkdir()
    (graphics / f"libEGL_nvidia.so.{driver}").touch()
    server = tmp_path / f"carla-{version}"
    server.mkdir()
    (server / ".installed").touch()
    if version == "1.0":
        package = server / "Carla--Linux-Shipping"
        wheel = package / "PythonAPI/carla/dist/carla-1.0-cp312-cp312-linux_x86_64.whl"
        wheel.parent.mkdir(parents=True)
        wheel.touch()
        (package / "CarlaUnreal.sh").touch()
        binary = package / "CarlaUnreal/Binaries/Linux/CarlaUnreal-Linux-Shipping"
        binary.parent.mkdir(parents=True)
        binary.touch()
    (tmp_path / "settings.json").write_text(json.dumps({"carla_port": 2000, "variant": "edge",
        "carla_version": version, "camera_renderer": "raster",
        "camera_resolution": [640, 360] if version == "1.0" else [1280, 720]}))
    config = load_config(Path(__file__).parents[1] / "config.yaml")
    monkeypatch.setattr("bridge.load_config", lambda *args, **kwargs: config)
    monkeypatch.setattr("ctypes.util.find_library", lambda _: None)
    monkeypatch.setattr(os, "chown", lambda *args: None)
    monkeypatch.setattr(os, "killpg", lambda *args: None)
    import pwd
    monkeypatch.setattr(pwd, "getpwnam", lambda _: SimpleNamespace(
        pw_dir=str(home), pw_uid=os.getuid(), pw_gid=os.getgid(), pw_name="carla-test"))
    monkeypatch.setattr(sys, "argv", ["worker", str(tmp_path), str(report)])
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace(Client=lambda *args: Client()))
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: driver)
    import socket
    monkeypatch.setattr(socket, "create_connection", lambda *args, **kwargs: (_ for _ in ()).throw(OSError()))
    stopped = []
    camera = SimpleNamespace(
        listen=lambda callback: callback(SimpleNamespace(raw_data=bytes([1, 2, 3, 255]) * 4096)),
        stop=lambda: stopped.append("camera-stop"), destroy=lambda: stopped.append("camera-destroy"))
    probe_vehicle = SimpleNamespace(destroy=lambda: stopped.append("vehicle-destroy"))
    probe_ticks = []
    restored = []
    world = SimpleNamespace(get_map=lambda: SimpleNamespace(name="/Game/Carla/Maps/Town10HD_Opt",
        get_spawn_points=lambda: [SimpleNamespace(location=SimpleNamespace(z=0))]),
        get_blueprint_library=lambda: SimpleNamespace(find=lambda kind: SimpleNamespace(kind=kind, set_attribute=lambda *args: None)),
        spawn_actor=lambda bp, *args: probe_vehicle if bp.kind.startswith("vehicle.") else camera,
        get_settings=lambda: SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None),
        apply_settings=lambda settings: restored.append(settings),
        tick=lambda: probe_ticks.append(True) or len(probe_ticks))
    rig_active = False

    class Rig:
        def __init__(self, world, vehicle, cfg):
            assert vehicle is probe_vehicle
            assert cfg["carla"]["camera_renderer"] == "raster"
            self.cfg = cfg

        def spawn_all(self):
            nonlocal rig_active
            rig_active = True
            for name in ("front_left", "front_wide", "front_right", "rear_left", "rear_right", "front_tele"):
                self.cfg["cameras"][name]["projection"] = "test_lens"

        def collect_frames(self, frame_id, timeout):
            assert frame_id >= 3
            if failure == "rig":
                raise TimeoutError("Camera front_left did not deliver frame")
            pixels = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
            return {name: SimpleNamespace(rgb=pixels) for name in self.cfg["cameras"] if name != "resolution"}

        def destroy(self):
            nonlocal rig_active
            rig_active = False
            stopped.append("rig-destroy")

    def free_memory():
        assert rig_active
        if prediction is not None:
            return (8.139964416e9, 24e9)
        return (8e9 if failure == "memory" else 24e9, 24e9)

    monkeypatch.setattr("bridge.camera_manager.CameraManager", Rig)
    monkeypatch.setattr("torch.cuda.mem_get_info", free_memory)
    launched = False

    class Client:
        def get_client_version(self):
            return version

        def set_timeout(self, _):
            pass

        def get_server_version(self):
            if not launched:
                raise RuntimeError("RPC unavailable")
            return "0.9.16" if failure == "version" else version

        def get_world(self):
            return world

    process = SimpleNamespace(pid=12345, returncode=1, poll=lambda: 1 if failure == "engine" else None,
                              wait=lambda **kwargs: stopped.append("server"))

    installed = []
    drive_started = False

    def run(command, **kwargs):
        nonlocal drive_started
        output = "deviceName = NVIDIA L4"
        if command[:3] == ["uv", "pip", "install"]:
            assert command[-1] == str(wheel)
            installed.append(True)
        if "ldd" in command:
            output = "libmissing.so => not found" if failure == "dependencies" else "libc.so.6 => /lib/libc.so.6"
        if str(tmp_path / "carla_smoke.py") in command:
            drive_started = True
            assert (report / "carla-render-probe.jpg").exists()
            if failure == "drive":
                raise subprocess.CalledProcessError(1, command)
        return subprocess.CompletedProcess(command, 0, output, "")

    def start(command, **kwargs):
        nonlocal launched
        launched = True
        if version == "1.0":
            assert installed and kwargs["cwd"] == package
        log = next(arg.removeprefix("-abslog=") for arg in command if arg.startswith("-abslog="))
        Path(log).write_text("LogVulkanRHI: test engine failure\n")
        return process

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(subprocess, "Popen", start)
    script = embedded_script(notebook["carla"], "CARLA_LOCAL")
    if failure is None:
        exec(compile(script, "<Colab local server>", "exec"), {})
    else:
        exception = (subprocess.CalledProcessError if failure == "drive" else ValueError if failure == "version"
                     else TimeoutError if failure == "rig" else RuntimeError)
        with pytest.raises(exception):
            exec(compile(script, "<Colab local server>", "exec"), {})
    info = json.loads((report / "carla-server.json").read_text())
    assert info["status"] == ("PASSED" if failure is None else "FAILED")
    if prediction is not None:
        assert drive_started == (failure is None)
        if failure is None:
            assert info["required_free_vram_gb"] == pytest.approx(6.179737088)
            assert info["recommended_free_vram_gb"] == pytest.approx(8.179737088)
            assert info["vram_headroom_gb"] == pytest.approx(1.960227328)
            assert info["memory_basis"] == "measured_peak"
        elif prediction["variant"] == "r1":
            assert info["required_free_vram_gb"] == 16
            assert info["memory_basis"] == "model_guideline"
        else:
            assert info["required_free_vram_gb"] == 9
    if failure is not None:
        assert info["error"]
    if failure == "dependencies":
        assert "libmissing.so => not found" in (report / "carla-dependencies.log").read_text()
        assert "command" not in info
    else:
        assert info["initial_map"] == ("package-default" if version == "1.0" else "/Game/Carla/Maps/Town03")
        assert ("CarlaUnreal.sh" if version == "1.0" else "CarlaUE4-Linux-Shipping") in " ".join(info["command"])
        assert "-unattended" in info["command"]
        if version == "0.9.16":
            assert info["command"].index(info["initial_map"]) > info["command"].index("CarlaUE4")
        assert "test engine failure" in (report / "carla-engine.log").read_text()
        assert "server" in stopped
    if failure in ("drive", None):
        assert info["phase"] == ("drive" if failure == "drive" else "complete")
        assert info["rpc"] == "PASSED" and info["rgb_probe"] is True
        assert info["world"] == "/Game/Carla/Maps/Town10HD_Opt"
        assert stopped[:2] == ["camera-stop", "camera-destroy"]
        assert info["rig_probe"]["frames"] == 3
    if failure in ("rig", "memory", "drive", None):
        assert "rig-destroy" in stopped and "vehicle-destroy" in stopped
        assert restored[-1].synchronous_mode is False
    if failure in ("rig", "memory"):
        assert info["phase"] == failure


@pytest.mark.parametrize("failure", [None, "collision", "inference"])
def test_notebook_drive_reuses_current_world(notebook, tmp_path, monkeypatch, capsys, failure):
    config = load_config(Path(__file__).parents[1] / "config.yaml")
    (tmp_path / "settings.json").write_text(json.dumps({"variant": "edge",
        "carla_host": "127.0.0.1", "carla_port": 2000, "nav_text": "Follow the lane.", "max_steps": 2,
        "live_preview": True, "trajectory_smoothing": True,
        "stop_on_collision": failure == "collision",
        "initial_speed_kmh": 10, "max_speed_kmh": 30, "camera_resolution": [640, 360],
        "camera_renderer": "raster", "traffic_vehicles": 0, "route_navigation": True, "route_seed": 3,
        "trajectory_samples": 0, "yolo_detection": True, "safety_monitor": True}))
    cleaned = []

    class Bridge:
        def __init__(self, config, recordings):
            assert config["carla"]["world"] is None
            assert config["vehicle"]["initial_speed_kmh"] == 10
            assert config["controller"]["target_speed_kmh"] == 30
            assert config["controller"]["trajectory_smoothing"] is True
            assert config["controller"]["max_throttle"] == 1.0
            assert config["run"]["stop_on_collision"] == (failure == "collision")
            assert config["run"]["max_steps"] == 2
            assert config["cameras"]["resolution"] == [640, 360]
            assert config["carla"]["camera_renderer"] == "raster"
            assert config["navigation"]["route"] is True and config["navigation"]["seed"] == 3
            assert config["alpamayo"]["num_traj_samples"] == 6
            assert config["detector"]["enabled"] is True and config["detector"]["safety_monitor"] is True
            self.client = SimpleNamespace(crashed=False, world=SimpleNamespace(
                get_map=lambda: SimpleNamespace(name="Town10HD_Opt")))
            self.controller = SimpleNamespace(desired_speed_kmh=0.0, planned_acceleration_ms2=0.0)
            self.session_dir = recordings / "test"
            self.steps = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            cleaned.append(True)

        def metrics_summary(self):
            return {"steps": self.steps, "driving_score": None}

        def step(self):
            self.steps += 1
            if failure is not None and self.steps == 2:
                self.client.crashed = failure == "collision"
                raise RuntimeError(f"{failure} detected")
            return SimpleNamespace(output=SimpleNamespace(trajectory=[[0, 0]] * 64, selected=2),
                nav_text="Turn left in 20m", safety_override=self.steps == 1,
                detections=[Detection("car", 0.9, [20, 20, 120, 120], [12.0, 0.0])],
                control_trajectory=[[index / 2, 0] for index in range(1, 65)],
                state=SimpleNamespace(frame=21 + self.steps, x=10, y=20, speed_kmh=0.0),
                command=SimpleNamespace(to_dict=lambda: {"throttle": 0.1}),
                frames={"front_wide": np.full((360, 640, 3), [60 + 40 * self.steps, 110, 160], dtype=np.uint8)})

    monkeypatch.setattr("bridge.load_config", lambda *args, **kwargs: config)
    monkeypatch.setattr("bridge.CarlaBridge", Bridge)
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace(Client=lambda *args: SimpleNamespace(
        set_timeout=lambda _: None, get_client_version=lambda: "0.9.16", get_server_version=lambda: "0.9.16")))
    monkeypatch.setattr(sys, "argv", ["worker", str(tmp_path), str(tmp_path)])
    script = compile(embedded_script(notebook["carla"], "CARLA_SMOKE"), "<Colab drive>", "exec")
    if failure is None:
        exec(script, {})
    else:
        with pytest.raises(RuntimeError, match=failure):
            exec(script, {})
    info = json.loads((tmp_path / "carla.json").read_text())
    assert (info["steps"], info["session"], info["world"]) == (2 if failure is None else 1, "recordings/test", "Town10HD_Opt")
    assert info["status"] == ("PASSED" if failure is None else "FAILED")
    assert info["planned_steps"] == 2
    assert info["collision_detected"] == (failure == "collision")
    if failure:
        assert failure in info["error"]
    assert info["motion"]["status"] == "STATIONARY" and info["motion"]["distance_m"] == 0
    assert info["requested_initial_speed_kmh"] == 10 and info["initial_observed_speed_kmh"] == 0
    assert info["max_speed_kmh"] == 30
    assert info["trajectory_smoothing"] is True and info["max_throttle"] == 1.0
    assert info["driving_quality"] == "NOT_EVALUATED"
    assert info["traffic"]["spawned"] == 0
    assert info["metrics"] == {"steps": 2, "driving_score": None}
    preview = np.asarray(Image.open(tmp_path / 'carla-live.jpg'))
    box = (preview[:, :, 0] > 200) & (preview[:, :, 1] > 150) & (preview[:, :, 2] < 90)
    assert box[40:120, 18:25].sum() > 100  # left box edge, below the caption
    assert preview[-20, -20].astype(int) == pytest.approx([140 if failure is None else 100, 110, 160], abs=5)
    cyan = (preview[:, :, 0] < 100) & (preview[:, :, 1] > 180) & (preview[:, :, 2] > 200)
    assert cyan.sum() > 20
    log = capsys.readouterr().out
    assert '[Live] Frame 22' in log
    assert "Nav 'Turn left in 20m'; Kandidat 2; NOTBREMSUNG" in log
    assert ('[Live] Frame 23' in log) == (failure is None)
    assert not (tmp_path / 'carla-live.tmp.jpg').exists()
    assert cleaned


@pytest.mark.parametrize("fail_step", [False, True])
def test_traffic_skips_occupied_spawns_and_cleans_up_on_drive_failure(notebook, tmp_path, monkeypatch, fail_step):
    (tmp_path / "repo").mkdir()
    (tmp_path / "repo/config.yaml").write_text((Path(__file__).parents[1] / "config.yaml").read_text())
    settings = {"variant": "edge", "carla_version": "1.0", "carla_host": "127.0.0.1",
                "carla_port": 2000, "nav_text": "Follow the lane.", "max_steps": 1,
                "initial_speed_kmh": 15, "max_speed_kmh": 30, "camera_resolution": [640, 360],
                "camera_renderer": "raster", "traffic_vehicles": 2}
    (tmp_path / "settings.json").write_text(json.dumps(settings))
    sync_states, destroyed, autopilot, attempts, closed = [], [], [], [], []
    manager = SimpleNamespace(set_synchronous_mode=sync_states.append,
                              set_random_device_seed=lambda seed: None)
    client = SimpleNamespace(get_trafficmanager=lambda port: manager,
                             apply_batch=destroyed.extend)
    origin = object()
    points = [SimpleNamespace(distance=distance, location=SimpleNamespace(distance=lambda _, d=distance: d))
              for distance in (40, 10, 0, 20, 30)]
    car = SimpleNamespace(get_attribute=lambda _: SimpleNamespace(as_int=lambda: 4),
                          set_attribute=lambda *args: None)
    bike = SimpleNamespace(get_attribute=lambda _: SimpleNamespace(as_int=lambda: 2))

    def spawn(blueprint, point):
        assert blueprint is car
        attempts.append(point.distance)
        if point.distance == 20:
            return None
        return SimpleNamespace(id=point.distance, set_autopilot=lambda enabled, port: autopilot.append((enabled, port)))

    world = SimpleNamespace(get_map=lambda: SimpleNamespace(name="Town10HD_Opt", get_spawn_points=lambda: points),
                            get_blueprint_library=lambda: SimpleNamespace(filter=lambda _: [car, bike]),
                            try_spawn_actor=spawn)

    class Bridge:
        def __init__(self, config, recordings):
            self.client = SimpleNamespace(crashed=False, world=world, client=client, vehicle=SimpleNamespace(get_location=lambda: origin))
            self.controller = SimpleNamespace(desired_speed_kmh=15, planned_acceleration_ms2=0.0)
            self.session_dir = recordings / "test"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(True)

        def metrics_summary(self):
            return {}

        def step(self):
            assert sync_states == [True] and len(autopilot) == 2
            if fail_step:
                raise RuntimeError("inference failed")
            return SimpleNamespace(output=SimpleNamespace(trajectory=[[1, 0]] * 64, selected=0),
                nav_text="Continue straight", safety_override=False, detections=None,
                state=SimpleNamespace(frame=24, x=10, y=20, speed_kmh=15),
                command=SimpleNamespace(to_dict=lambda: {"throttle": 0.0}))

    monkeypatch.setattr("bridge.CarlaBridge", Bridge)
    monkeypatch.setitem(sys.modules, "carla", SimpleNamespace(Client=lambda *args: SimpleNamespace(
        set_timeout=lambda _: None, get_client_version=lambda: "1.0", get_server_version=lambda: "1.0"),
        command=SimpleNamespace(DestroyActor=lambda actor_id: actor_id)))
    monkeypatch.setattr(sys, "argv", ["worker", str(tmp_path), str(tmp_path)])
    script = compile(embedded_script(notebook["carla"], "CARLA_SMOKE"), "<Colab traffic>", "exec")
    if fail_step:
        with pytest.raises(RuntimeError, match="inference failed"):
            exec(script, {})
    else:
        exec(script, {})
    info = json.loads((tmp_path / "traffic.json").read_text())
    assert info["requested"] == info["spawned"] == 2
    assert attempts == [20, 30, 40] and info["actor_ids"] == destroyed == [30, 40]
    assert autopilot == [(True, 8000), (True, 8000)] and sync_states == [True, False]
    assert closed


@pytest.fixture
def server_lifecycle(notebook):
    tree = ast.parse(embedded_script(notebook["carla"], "CARLA_LOCAL"))
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    scope = dict(os=os, signal=signal, subprocess=subprocess, time=time, carla=SimpleNamespace(Client=None))
    exec(compile(ast.Module(body=helpers, type_ignores=[]), "<Colab CARLA lifecycle>", "exec"), scope)
    return scope


class FakeCarlaClient:
    def __init__(self, host, port):
        pass

    def set_timeout(self, timeout):
        pass


def test_local_server_readiness_and_child_cleanup(server_lifecycle, tmp_path):
    ready = tmp_path / "ready"
    child = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('child ready', flush=True); time.sleep(60)"
    script = (f"import subprocess, sys, time; from pathlib import Path; "
              f"p = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE); "
              f"p.stdout.readline(); Path({str(ready)!r}).touch(); time.sleep(60)")
    # The child keeps an inherited stderr pipe open until its process group dies.
    process = subprocess.Popen([sys.executable, "-c", script], stderr=subprocess.PIPE, start_new_session=True)

    class Client(FakeCarlaClient):
        def get_server_version(self):
            if not ready.exists():
                raise RuntimeError("RPC not ready")
            return "0.9.16"

        def get_world(self):
            return "test world"

    try:
        server_lifecycle["carla"].Client = Client
        _, world = server_lifecycle["wait_for_server"](process, "127.0.0.1", 2000, timeout=5)
        assert world == "test world"
    finally:
        server_lifecycle["stop_server"](process)
    process.communicate(timeout=2)
    assert process.returncode is not None


@pytest.mark.parametrize("mode,exception", [("crash", RuntimeError), ("timeout", TimeoutError)])
def test_local_server_start_failure_is_reported(server_lifecycle, mode, exception):
    script = "raise SystemExit(7)" if mode == "crash" else "import time; time.sleep(60)"
    process = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)

    class Client(FakeCarlaClient):
        def get_server_version(self):
            raise RuntimeError("RPC unavailable")

    try:
        server_lifecycle["carla"].Client = Client
        if mode == "crash":
            process.wait(timeout=2)
        with pytest.raises(exception, match="CARLA"):
            server_lifecycle["wait_for_server"](process, "127.0.0.1", 2000, timeout=0.1)
    finally:
        server_lifecycle["stop_server"](process)


def test_local_server_reports_world_readiness_failure(server_lifecycle):
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)

    class Client(FakeCarlaClient):
        def get_server_version(self):
            return "0.9.16"

        def get_world(self):
            raise RuntimeError("map still loading")

    try:
        server_lifecycle["carla"].Client = Client
        with pytest.raises(TimeoutError, match="world not ready.*map still loading"):
            server_lifecycle["wait_for_server"](process, "127.0.0.1", 2000, timeout=0.1)
    finally:
        server_lifecycle["stop_server"](process)


def test_quick_run_installs_only_the_selected_runtime_and_skips_contract_checks(notebook):
    calls = []
    scope = {"QUICK_RUN": True, "VARIANT": "edge", "RESULTS": {}, "UV": "uv", "REPO": Path("/repo"),
             "CARLA_VERSION": "1.0", "YOLO_DETECTION": True, "RUN_CARLA_DRIVE": True, "START_CARLA_IN_COLAB": True,
             "ENV_PYTHON": {"edge": "edge/bin/python"}, "RUNTIMES": ("edge",),
             "run_check": lambda name, command, **kwargs: calls.append((name, command)),
             "shutil": SimpleNamespace(which=lambda name: "/usr/bin/ffmpeg"), "Path": Path}
    exec(compile(notebook["install"], "<install>", "exec"), scope)
    exec(compile(notebook["contracts"], "<contracts>", "exec"), scope)
    assert [name for name, _ in calls] == ["torch-edge", "runtime-edge", "versions-edge"]
    assert calls[1][1][-1] == "/repo[edge,test,video,yolo]"
    assert scope["CONTRACTS_OK"] is True
    assert {scope["RESULTS"][name]["status"] for name in ("tests-edge", "tests-nano-super", "wheel-import")} == {"SKIPPED"}
