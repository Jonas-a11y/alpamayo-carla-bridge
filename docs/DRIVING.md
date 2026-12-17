# Driving quality, metrics and teacher data

The defaults follow NVIDIA's published closed-loop protocol for Alpamayo 2 Edge
in [AlpaSim](https://github.com/NVlabs/alpasim) as far as CARLA allows.

## Route navigation

With `navigation.route: true` (Edge and 1.5 only), the bridge plans a random
route over CARLA's lane graph from the spawn lane. Each junction branch is chosen
by a generator seeded with `navigation.seed`. Every step, the route's next 80 m
are converted into the ego frame and classified with AlpaSim's
`route_to_nav_text`. Its output is the trained wording: `Turn left in 23m`,
`Turn right in 8m` or `Continue straight`. Turns are announced between 5 and
40 m ahead. Leaving the route by more than 8 m replans from the nearest lane and
counts a `route_replans` event. `alpamayo.nav_text` (default
`Continue straight`) is used when no route is planned. An explicit
`bridge.step(nav_text=...)` overrides both.

## Candidate selection

Edge samples six trajectories per step (`alpamayo.num_traj_samples: 6`). Each
candidate has its own reasoning. `trajectory_selection: closest_lateral` ports
AlpaSim's rule: drive the candidate whose lateral offset is closest to the
previous step's chosen plan, which is kept in world coordinates and moved into
the current ego frame. Always driving sample 0 makes the path jump between
modes such as keeping and changing lanes. The first step uses sample 0.
`first` disables the rule. Switching to R1, 1.5 or Super resets the sample
count to 1 because one 10B sample already needs about 24 GB VRAM.

## Run metrics

Each recording contains `metrics.json`, modelled on the CARLA Leaderboard 2.1
score: driving score = route completion × `1 / (1 + Σ coefficient × count)`.

| Infraction | Coefficient | Detection |
|---|---|---|
| Pedestrian collision | 1.0 | `sensor.other.collision`, `walker.*` |
| Vehicle collision | 0.7 | `vehicle.*` |
| Static collision | 0.6 | any other actor |
| Red light | 0.4 | leaving a red light's trigger volume forward |

Repeated contact with one actor within 2 s counts once. The file also reports
distance, speed, collisions per km, lane invasions (`sensor.other.lane_invasion`),
solid-line crossings, the share of off-road steps, safety-monitor interventions
and inference time. Red-light detection is an approximation of scenario_runner's
stop-line test. Run several seeds before comparing settings; one rollout is noisy.

## YOLO detection and safety monitor

`detector.enabled: true` runs a pretrained Ultralytics model (default
`yolo26n.pt`, COCO classes) on `detector.camera` after each inference. Install
it with `pip install -e '.[yolo]'`; Ultralytics is AGPL-3.0. Detections never
change Alpamayo's inputs. The bottom centre of each box is intersected with
the flat road through the calibrated lens, which gives a monocular distance. The
video and Colab live preview draw the boxes.

`detector.safety_monitor: true` additionally brakes fully when a person,
bicycle, car, motorcycle, bus or truck lies within 1.5 m of the planned path and
inside the stopping distance (5 m/s² plus 4 m). The model's own command is still
recorded as `model_control`. Keep the monitor off when collecting pure teacher
data.

## Recording as teacher data

The recording directory is intended as a distillation dataset. Each
`data.jsonl` row holds:

- all camera JPEGs for the step and the ego state;
- the navigation text;
- every sampled candidate trajectory, its reasoning and the selected index;
- the smoothed control path;
- model and applied controls;
- detections;
- inference time.

`metadata.json` stores the full configuration, including model revision,
sampling and calibrated cameras.

A student model, for example a YOLO backbone with a trajectory head, can learn
the selected trajectory, or the full candidate set, from the same images and
navigation text. For DAgger, let the student drive and query the teacher on the
same synchronous observations. Alpamayo checkpoints use the OpenMDW-1.1 licence,
which places no restriction on using model outputs. Data from NVIDIA's
PhysicalAI-AV datasets has separate terms.
