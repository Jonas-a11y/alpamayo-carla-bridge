# Camera configuration

[README](../README.md) · [Model profiles](MODELS.md) · [First-run tutorial](TUTORIALS.md#2-first-edge-drive)

All cameras are attached to the actor origin. The default 1280 × 720 images use
the public RDS-HQ poses and Kannala–Brandt calibration from the
[official CARLA Alpamayo rig](https://github.com/carla-simulator/carla/blob/e05686dffc020147bc39719fc0b2ace0fbd58568/PythonAPI/examples/av_stacks/alpamayo/alpamayo_rig.py).
CARLA 1.0 defaults to `sensor.camera.rgb_fisheye`, using normalized intrinsics
and four Kannala–Brandt coefficients to resample a raster cube-map render.
Set `carla.camera_renderer: raytraced` to use `sensor.camera.rt_lens` on 1.0.
The [official sensor reference](https://github.com/carla-simulator/carla/blob/1.0/Docs/ref_sensors.md#fisheye-cameras)
describes the shared lens models and calibration; raster rendering costs less
GPU time and memory, with lower peripheral detail than direct ray tracing.
On 0.9.16, the bridge reprojects a
wide pinhole render before recording or model input. This fallback matches the
ray geometry but has lower peripheral detail than native lens rendering.
The NVIDIA helper then resizes to its per-camera pixel budgets.
The Colab notebook defaults to `CAMERA_RENDERER="raster"` and uses 640 × 360 for 1.0 to reduce render memory, with the same
normalized lens intrinsics. It tests the full active rig and available VRAM
before loading the driving model.
For the raster tele camera, the cube-face size follows the calibrated focal
length so the narrow view has enough source pixels. At 640 × 360 output this
uses 2459-pixel faces; other cameras keep the default size. The effective
`face_size` is saved in metadata. This improves sampling, with additional GPU
memory measured by the complete-rig preflight; it does not change the lens or
apply artificial sharpening.

## Default rig

| Name | Model ID | FOV | Actor-relative position (m) | CARLA yaw |
| --- | --- | --- | --- | --- |
| front_left | 0 (cross left) | 120° | 1.073, −0.938, 0.918 | −66.083° |
| front_wide | 1 | 120° | 0.297, 0.010, 1.436 | 0.489° |
| front_right | 2 (cross right) | 120° | 1.078, 0.955, 0.929 | 66.837° |
| rear_left | 3 | 70° | 0.629, −1.039, 0.885 | −151.681° |
| rear_right | 5 | 70° | 0.608, 1.005, 0.896 | 162.201° |
| front_tele | 6 | 30° | 0.267, −0.074, 1.444 | 0.872° |

Edge and Super use all six cameras. R1 and 1.5 use IDs 0, 1, 2 and 6. The front_left/front_right
names are retained for the cross-camera views and existing video layout.

Camera positions use CARLA X forward, Y right and Z up, relative to the actor.
Negative yaw turns left; positive pitch tilts upward. These positions are
translated from the source rear-axle rig using the default −1.4 m offset. Full
pitch/roll and lens parameters are in `config.yaml`. Front wide and tele heights
are raised above the actual vehicle bounding box when needed; effective heights
and projection backend are recorded in session metadata. The model ego origin
is separately configured by `vehicle.rear_axle_x`;
the default −1.4 m is an approximate Model 3 rear-axle offset, not a measured
calibration. Recorded ego states and model history use that origin.

## Temporal profile

| Model | Front wide and tele | Other active cameras | Ego poses |
| --- | --- | --- | --- |
| Edge | −2, −1, −0.5, −0.1, 0 s | −1, −0.1, 0 s | 20 at 0.1 s, ending now |
| R1 / 1.5 / Super | −0.3, −0.2, −0.1, 0 s | −0.3, −0.2, −0.1, 0 s | 16 at 0.1 s, ending now |

The bridge captures every synchronous tick, keeps actual frame IDs/timestamps,
and selects these histories. It never duplicates a current image to fill the
window. A missing camera configuration, capture timeout, skipped frame or
incorrect timestamp is an explicit failure.
Two unrecorded initialization ticks precede history capture because the first
native lens camera can omit its first image on a fresh server
([CARLA #10230](https://github.com/carla-simulator/carla/issues/10230)).

Edge's helper applies front-camera pixel bounds of 163840–196608 and other-camera
bounds of 81920–98304. It sorts camera/time fields together, labels relative times,
resizes RGB uint8 images and applies checkpoint normalization.

## Inspecting the rig

On the CARLA host:

~~~bash
python scripts/setup_carla_cameras.py --config config.yaml
~~~

This saves a current snapshot per active camera under `camera_preview/` and
cleans up its actors. Adjust placement, FOV, resolution and rear-axle offset for
the actual blueprint before evaluating a driving run. The existing composite
video displays all six Edge/Super views, or all four R1/1.5 views, with projected
paths on front wide and tele and fixed world coordinates in the BEV.
The preview selects the variant from the YAML and needs CARLA and Pillow, but
does not load a model. To preview another rig, set `alpamayo.variant` in a copy
of the config before running the command.
