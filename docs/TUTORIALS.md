# Tutorials

[README](../README.md) · [Model setup](MODELS.md) · [Troubleshooting](TROUBLESHOOTING.md)

## 1. Install and import on a laptop

This checks the Python package without a simulator, CUDA or model downloads.
Run the following from a terminal with Git and Python 3.10+ installed:

~~~bash
git clone https://github.com/Jonas-a11y/alpamayo-carla-bridge.git
cd alpamayo-carla-bridge
python -m venv .venv
source .venv/bin/activate
pip install -e .
alpamayo-carla-drive --help
python -c 'from bridge import CarlaBridge, AlpamayoInference, ObservationBuffer; print("Import OK")'
~~~

On Windows use `.venv/Scripts/Activate.ps1` to activate in PowerShell.
Expected results: the CLI lists `--model {r1,r15,edge,super}` and the final
command prints `Import OK`. Importing creates no vehicle and loads no weights.
Starting a drive requires the target-host setup below. macOS can run core/CPU
checks, but the published CARLA 0.9.16 Python 3.12 wheels target Linux x86_64
and Windows; CUDA inference requires an NVIDIA GPU host.

## 2. First Edge drive

Use a dedicated CARLA 0.9.16 server and a Python 3.12 environment on the target
GPU host. The bridge loads the configured map if available and spawns a vehicle
at a random spawn point. Only one client should advance this synchronous world.

1. Clone the repository as above, then install the
   [Edge runtime](MODELS.md#edge) in its own environment. Check CUDA availability:

   ~~~bash
   python -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
   ~~~

   Expect `True` and your GPU's name. Log in with `hf auth login` and complete
   any access/license steps on the checkpoint's Hugging Face page. The first
   drive downloads uncached weights and processor assets.

2. Start the server in another terminal. For a Linux CARLA archive, run this
   from its extracted directory (the default RPC port is 2000):

   ~~~bash
   ./CarlaUE4.sh -RenderOffScreen
   ~~~

   On Windows, start `CarlaUE4.exe`. Offscreen rendering still produces camera
   images; CARLA's no-rendering mode does not provide the RGB input needed here.
   Keep the server running while using the bridge.

3. In the bridge checkout, copy `config.yaml` to `my-config.yaml` and edit it.
   Set `carla.host`/`port` to your server and choose an installed `carla.world`.
   Keep `sync_mode: true` and `fixed_delta: 0.1`. With `navigation.route: true`
   the bridge plans a lane-graph route and sends turn-by-turn text; otherwise it
   sends `alpamayo.nav_text` (default `Continue straight`). See
   [driving quality](DRIVING.md).

4. Inspect the cameras before loading the model:

   ~~~bash
   python scripts/setup_carla_cameras.py --config my-config.yaml
   ~~~

   Open the images under `camera_preview/`. Check visibility, orientation and
   occlusion, then adjust the [camera rig and rear-axle offset](CAMERA_CONFIG.md).
   Preview does not use model weights; it needs CARLA and Pillow from the video extra.

5. Run a short session:

   ~~~bash
   alpamayo-carla-drive --config my-config.yaml --model edge --max-steps 10 --no-video
   ~~~

   The bridge loads the model, brakes during 21 warmup ticks, then logs ten
   model decisions. Ten decisions advance one second of simulation, in addition
   to warmup; elapsed wall time depends on inference and rendering. During
   inference the synchronous simulator waits. Successful exit destroys spawned
   actors and restores the world's previous tick settings.

`--no-video` skips MP4 composition, but still records by default. To disable
both recording and composition, set `recording.enabled: false` in the YAML.
An inference/capture/collision error stops the run with a nonzero CLI exit status;
inspect the traceback using the [troubleshooting guide](TROUBLESHOOTING.md).

## 3. Use the bridge in your own Python project

Install this repository into your application's environment, alongside the
appropriate [model runtime](MODELS.md) and CARLA client. For example, with an
existing local checkout:

~~~bash
pip install -e /path/to/alpamayo-carla-bridge
~~~

The YAML and tutorial scripts are checkout files, not bundled package resources.
Pass an explicit config path when running outside the checkout. Save this as
`drive.py`, replacing the path with your own:

~~~python
from bridge import CarlaBridge, load_config

config = load_config("/path/to/alpamayo-carla-bridge/config.yaml", model="edge")
config["recording"]["enabled"] = False

with CarlaBridge(config) as bridge:
    for _ in range(10):
        result = bridge.step()
        print("simulation microseconds:", result.state.timestamp_us)
        print("navigation:", result.nav_text)
        print("first waypoint:", result.output.trajectory[0])
        print("reasoning:", result.output.reasoning)
        print("control:", result.command.to_dict())
~~~

Run with `python drive.py`. The context manager handles start and cleanup even
when the loop raises. `step()` captures one tick, predicts, applies control and
returns a `DriveStep`:

| Field | Meaning |
| --- | --- |
| `state` | Rear-axle-origin CARLA pose, speed in km/h, frame ID and simulation timestamp |
| `output.trajectory` | 64 `[x, y]` waypoints in meters, X forward/Y left, relative to the current ego pose |
| `control_trajectory` | Waypoints used for control and overlays, after optional temporal smoothing |
| `output.reasoning` | The selected candidate's reasoning text |
| `command` | Applied throttle, CARLA steer and brake |
| `frames` | Current camera RGB arrays, `uint8 [H, W, 3]` |

Navigation passed to `step()` applies to that decision. Omit it to use the YAML
instruction. After closing, the same `CarlaBridge` can start a new session with
fresh history and reuse its loaded model. To change model/device/checkpoint,
create a new bridge with the desired configuration.

### Switch to Alpamayo 1.5, R1 or Super

Use the separate Nano/Super environment and install the relevant upstream code
as described in [model setup](MODELS.md#alpamayo-1-15-and-2-super). For 1.5:

~~~python
config = load_config("/path/to/config.yaml", model="r15")
config["recording"]["enabled"] = False
with CarlaBridge(config) as bridge:
    result = bridge.step(nav_text="Turn right in 30m")
~~~

For R1 use `model="r1"` and `bridge.step()`; for Super use `model="super"`
and `bridge.step()`. Those two paths reject navigation text. 1.5 accepts an
optional instruction. Selecting another variant clears the old checkpoint
ID/revision; set custom checkpoint overrides after selecting the variant.

## 4. Record and inspect a run

With `recording.enabled: true`, choose your output root:

~~~bash
alpamayo-carla-drive --config my-config.yaml --max-steps 10 --recording-dir recordings --no-video
~~~

Each session has `frames/step_0001_<camera>.jpg`, `data.jsonl` and
`metadata.json`. The JSONL contains raw `predicted_trajectory` and the used
`control_trajectory`, reasoning, applied control
and actual poses; `ego_state.timestamp_us` is simulation time, while the top-level
`timestamp` is recording wall time. Metadata contains the configuration and spawn
information. Recordings store current views, not a complete replayable input
history or a CARLA world-state snapshot.

Install the video extra and ffmpeg to render later, without CUDA or CARLA:

~~~bash
pip install -e '.[video]'
ffmpeg -version
python scripts/compose_video.py recordings/YOUR_SESSION --config my-config.yaml
~~~

Replace `YOUR_SESSION` with the created directory name. The output is
`recordings/YOUR_SESSION/output.mp4`, showing the four front views, reasoning
and control/actual paths. Front-wide and tele views also show the control
path projected into the camera image. Projection uses the camera calibration
and ego origin saved in the session metadata; XY output is placed on the current
ego plane, so road slopes and calibration errors affect the overlay.
Edge and Super recordings also retain rear-camera
JPEGs. Omitting `--no-video` composes the video automatically after a successful
CLI run. In Python, the session path is available as `bridge.session_dir`.

## 5. Run checks without weights

Follow the two commands under [CPU contract checks](MODELS.md#cpu-contract-checks)
in their respective environments. They check the upstream input/prompt adapters
and simulated CARLA lifecycle without downloading checkpoints. A passing suite
does not validate driving quality. Evaluate camera calibration, inference
memory/latency and closed-loop behavior on the target CUDA/CARLA host.

## 6. Validate on Google Colab

Both notebooks stream installation/download output and worker messages as they
arrive. A quiet subprocess reports elapsed time every ten seconds. CARLA startup
reports RPC/world readiness, camera capture counts frames, and driving reports
completed steps with an estimated remaining time. Estimates use completed work;
model loading and downloads without a known total show their phase and elapsed
time. The same output is saved in the report logs, with Hugging Face tokens masked.

### Test CARLA first

Upload [carla_colab.ipynb](../notebooks/carla_colab.ipynb) to
[Google Colab](https://colab.research.google.com/), choose a GPU runtime, and
select **Runtime → Run all**. It installs only the CARLA 0.9.16 client, NumPy,
Pillow and Linux/video packages; no model download or Hugging Face login is needed.
Keep `RENDER_VIDEO=True` for the first run. Check `world` in the report for the
actual map: the packaged Shipping build can ignore the positional startup map.

The first test, `cpu-rpc`, starts the native server with rendering disabled and
checks its version and world API. The second, `gpu-rgb`, starts it with offscreen
NVIDIA Vulkan at standard graphics quality, spawns one RGB camera and drives
with fixed throttle. It requires nonempty images, increasing frame IDs, at least
15 distinct images out of 30 and at least 0.5 m of vehicle movement. A passing test produces
30 camera frames at 10 Hz and displays `gpu-rgb/carla-camera.mp4` (three seconds).

Each test stops its own server. A failed CPU test still allows the GPU test and
report export. Download `carla-only-report.zip` from the final cell; it contains
`summary.json`, each test's `result.json`, logs and the video when successful.
Compare the two statuses: CPU success confirms engine/RPC access, while GPU
success also confirms usable camera rendering. For a failure, inspect `phase`,
`error`, `server.log`, `vulkan.log`, `dependencies.log` and `engine.log` when present.
GPU memory and process states are recorded before shutdown. Failed starts also
capture direct RPC replies, listening sockets, CPU limits, native thread states
and backtraces; partial GDB output is retained on timeout.

A fresh installation needs about 8.35 GB download and 35 GB free disk. Running
both notebooks in the same Colab runtime reuses `/content/alpamayo-bridge-check`'s
CARLA installation. Interrupted CARLA/graphics downloads resume from their
existing file size over HTTP/1.1; connection resets and incomplete transfers get
up to four attempts. If they still fail, rerun the test cell in the same runtime
to keep the downloaded prefix. A runtime reset discards it.
An occupied RPC port fails explicitly; stop the existing
server or reset the runtime before rerunning. A supplied L4 run passed RPC and RGB
with 30 distinct frames and a three-second H.264 video at 10 Hz. Startup, capture
and cleanup took 26.47 seconds. The actual map was Town10HD_Opt. This confirms
CARLA rendering and camera motion; an Alpamayo-driven loop is a separate test.

### Test Alpamayo and the bridge

Download [alpamayo_colab.ipynb](../notebooks/alpamayo_colab.ipynb), upload it to
[Google Colab](https://colab.research.google.com/), choose a GPU runtime, and run
the cells in order. The notebook installs managed Python 3.12 environments for
Edge and Nano/Super, runs both CPU contract suites and verifies a built core wheel.
It does not change the Colab kernel's model dependencies or require a restart.

By default it then attempts real Edge inference on an official NVIDIA clip.
Select another variant at the top to test its weights. Supply Hugging Face access
to the chosen model and the PhysicalAI-AV dataset through a Colab `HF_TOKEN`
secret or the masked prompt. Tokens are passed in memory, and the downloadable
report contains logs/results rather than credentials or model caches.

L4/A100 are useful targets for Edge; Nano needs at least 24 GB VRAM. T4 lacks
native BF16, and Super usually exceeds Colab GPU memory. Unsupported GPU/memory
conditions explicitly skip inference, while all adapter tests still run. The
notebook reports failures and skips separately and records the tested Bridge
commit. A dataset prediction alone does not validate closed-loop driving.
The current notebook also bundles the unpublished controller/video corrections
as source files and applies them before installation and tests. Its report records
the upstream base commit plus per-file SHA-256 hashes in `bridge-local-files.json`;
the built wheel contains the applied source. This permits a complete Colab rerun
without waiting for a GitHub push.

To try the complete drive in Colab, set `RUN_CARLA_DRIVE=True` and leave
`START_CARLA_IN_COLAB=True`. `CARLA_VERSION="1.0"` is the default: the official
Linux archive is about 14.1 GB and the worker budgets at least 40 GB free
disk before downloading. It installs the matching packaged Python 3.12 wheel
and launches `CarlaUnreal.sh` from its package directory. PyPI's 0.9.16 client
cannot connect to this UE5 server. Choose `CARLA_VERSION="0.9.16"` for the smaller
UE4 alternative (8.35 GB download, 35 GB free disk). The worker starts
it as a separate user in off-screen Vulkan mode and connects to `127.0.0.1`.
It checks the server version, a real RGB camera frame and three synchronized
image sets from the complete model rig before loading the driving model. Rig
previews are saved as `carla-rig-*.jpg`. The free-memory gate measures VRAM while
that rig is active, including the native ray-tracing allocation. After a successful dataset prediction,
the memory preflight uses the larger allocated/reserved peak across model loading
and inference. An additional 2 GB is recommended headroom: a smaller reserve is
reported and the drive proceeds when the measured peak fits. The measured clip
does not guarantee that every driving input fits; an actual CUDA failure still
fails the drive. Reports without a reserved-memory measurement use the allocated
peak; without a matching model prediction, the model guidelines apply.
CARLA's GPU use can make L4 memory tight; A100 offers more
room. CARLA 1.0 recommends 16 GB VRAM for the simulator itself; a shared Colab
GPU must have sufficient memory for both rendering and Alpamayo. The supplied
driving reports validate the older 0.9.16 path. The first 1.0 report confirms
server/client readiness, raster RGB and model loading, but failed on the first
native lens-camera frame. Two initialization ticks before capture address the
matching [upstream first-frame issue](https://github.com/carla-simulator/carla/issues/10230);
the corrected full 1.0 drive still needs Colab validation. A second report stalled
inside the third ray-traced rig tick even at 640 × 360, before model loading.
The notebook now defaults to `CAMERA_RENDERER="raster"`: 1.0 uses CARLA's
calibrated cube-map `sensor.camera.rgb_fisheye`, with the same normalized
intrinsics and Kannala–Brandt polynomial. `raytraced` remains an explicit 1.0
option for investigating that renderer. The report names the renderer, last
rig stage/frame and GPU memory snapshot before server cleanup.

`TRAFFIC_VEHICLES` defaults to 10; set it to 0 for an empty-road run. After
bridge startup the notebook spawns four-wheel vehicles at nearby available
road spawn points at least 20 m from the ego actor. CARLA's Traffic Manager
uses synchronous mode and its normal traffic rules; it advances only when the
bridge ticks. Requested/actual counts and actor IDs are saved in `traffic.json`.
The notebook removes its own traffic actors and disables Traffic Manager
synchronous mode on success or failure. This is part of the Colab drive harness.
If Colab exposes CUDA without graphics libraries,
the worker extracts the matching official NVIDIA archive for user-space
graphics libraries only. It does not run the driver installer. A Colab runtime
without usable NVIDIA Vulkan is reported as a failure with diagnostic logs.
The supplied L4 runs confirmed real Edge inference and CARLA RGB rendering with
NVIDIA's headless EGL ICD. The readiness failure came from reusing a client whose
initial connection was attempted before the server listened. This is the known
[CARLA/rpclib startup issue #3707](https://github.com/carla-simulator/carla/issues/3707).
Both notebooks now create a fresh client for each readiness attempt and retain
the successfully connected client for subsequent world and camera operations.
The worker uses unattended mode and exports console, Vulkan-loader and dependency
diagnostics, plus the engine log when the packaged build produces one. Timeout
messages distinguish RPC connection from world loading and retain the last API
error. The notebook sets `carla.world` to `None` and drives in the already loaded,
RGB-tested world, avoiding a second map load that timed out in the supplied run.
Check `world` in `carla-server.json` or `carla.json` for the actual map. The server
report records RPC/RGB success separately and reports `FAILED` with `phase: drive`
if the subsequent bridge run fails. Outside the notebook, set `carla.world` to an
installed map to select it, or YAML `null` to reuse the current world.

The worker stops its own server process group on completion or error. Archives
and extracted files are outside the report; repeated runs reuse the installation.
For an external server, disable `START_CARLA_IN_COLAB`, choose its `CARLA_VERSION`
and fill in `CARLA_HOST` with an address reachable from Colab. For 1.0, upload
its Linux cp312 wheel from `PythonAPI/carla/dist` and set `CARLA_CLIENT_WHEEL`
to its Colab path. Both client and server versions are checked before driving.

The notebook enables the drive and `RENDER_VIDEO=True` by default. For a moving
start, the vehicle first settles for five simulation ticks (0.5 s). It then holds
`INITIAL_SPEED_KMH` (15 by default) with CARLA's local-space constant velocity
during its 1.6–2.1-second observation history and the first driving capture.
The hold is disabled before the first inference/control command and on cleanup.
Startup logs requested and measured speed; a measured speed below 80% of the
requested value fails explicitly rather than reporting a successful rolling start.
Set it to zero to start stopped. `MAX_SPEED_KMH` (50 by default) caps the
controller's requested speed, and the initial speed must not exceed it. The
model can brake after startup. In your own config, use `vehicle.initial_speed_kmh`
and `controller.target_speed_kmh`; ordinary CLI/config runs default to zero initial speed.

`STOP_ON_COLLISION=False` lets the same vehicle continue after a collision. Set
True to stop at the first collision; YAML uses `run.stop_on_collision`. Collision
warnings remain in the log, and `carla.json` records the setting, collision flag,
actual step count and error even after a failed drive. The video cell renders
completed recordings after collisions, inference errors or server failures, and
can recover a session even without `carla.json`. `video.json` marks partial runs
and records the actual frame count. An interrupted final JSONL write is omitted;
no video is produced if there are no saved driving frames.

With LIVE_PREVIEW=True, the drive cell shows one front-wide image widget with the
calibrated control path, frame/step and actual/target speeds. Progress stays
in a bounded scroll area below it and in the report log. The widget updates after
each inference and retains the latest image while synchronous CARLA waits for
the next model decision. This adds no simulation ticks or extra GPU rendering;
the image comes from the model's existing capture. Set False to disable it.

`SMOOTH_TRAJECTORY=True` enables experimental temporal averaging in the notebook.
It mixes 60% of the current plan with 40% of the previously smoothed plan, so older
predictions carry progressively less weight. The old horizon is shifted using
simulation time and its remaining segments are rotated into the current ego frame
and reanchored at the measured pose. Beyond the previous horizon, only new segments
continue the path. Stop/reverse predictions immediately bypass smoothing and clear
history. Set False for direct model outputs; YAML uses
`controller.trajectory_smoothing` and defaults to false. This experiment affects
both steering and requested speed; compare raw and control paths in `data.jsonl`.
`controller.max_throttle` now defaults to 1.0, allowing full CARLA throttle. This
value is a normalized actuator input; physical acceleration depends on the vehicle.
The last preview is included as carla-live.jpg. The same overlay function serves
the preview and the recorded video.

After a successful CARLA drive, it composes the recorded camera sequence with the path
overlay, telemetry and reasoning. The default `MAX_STEPS=50` yields about five
seconds of simulation footage at 10 frames/s. Inference may take several minutes
of wall time for those decisions; rendering adds no driving steps.

The video appears in the notebook and is exported as `carla-drive.mp4` alongside
`video.json` in the ZIP. If CARLA fails or is disabled, rendering is explicitly
skipped. A dataset snapshot is not substituted for a driving video. Prediction
JSON, PNG and the sample snapshot remain available for dataset inference.
Isolated workers use Matplotlib's `Agg` backend so Colab's kernel-specific inline
backend does not prevent imports.

The speed controller derives its mean target from the first predicted second at 10 Hz,
caps that target at `controller.target_speed_kmh`, and clips PID output directly
to the throttle/brake limits. Longitudinal gains act on speed error in km/h; the
speed cap is not an output normalization factor. The derivative uses measured
speed so changing model targets do not create braking spikes below target speed.
While below target, positive planned acceleration adds throttle feed-forward,
estimated from the velocity slope of those same ten segments. The mean target
remains unchanged. `controller.acceleration_feedforward` defaults to 0.45 in
the supplied Model 3 config (throttle per m/s²), based on the observed response
in the 300-step CARLA 1.0 run; it is a starting estimate requiring a new driving
run, not a calibration for other vehicles. Set it to zero to use PID alone.
A predicted and measured speed below 0.1 km/h holds the brake to suppress numerical
creep. Overspeed cannot produce throttle through a positive derivative term;
reverse/no-forward-progress prefixes request a stop. Steering uses pure pursuit
with measured wheelbase, maximum wheel angle and speed-dependent steering curve.
The default rig follows the published camera poses and Kannala–Brandt lenses:
native raster `rgb_fisheye` on 1.0, pinhole reprojection on 0.9.16; `rt_lens`
is an explicit 1.0 option. Effective calibration
is saved in metadata. The Colab notebook uses 640 × 360 on 1.0 to reduce render
memory; the YAML default and 0.9.16 notebook remain 1280 × 720. Normalized lens
intrinsics preserve the field of view at either resolution. These changes need
vehicle-specific driving validation.

Check actual versus target speed, throttle, brake and steering in the log/video.
The log and recording save `planned_acceleration_ms2` alongside `desired_speed_kmh`;
`carla.json` and the summary separately
report traveled distance and `MOVING`/`STATIONARY` (less than 5 cm). A successful
execution can be stationary when the model keeps predicting a stop at a sign.
`driving_quality: NOT_EVALUATED` makes clear that `PASSED` is a technical check.
The renderer preserves camera aspect ratios and uses fixed world-map bounds
for the whole video, while retaining genuine changes between model forecasts.
