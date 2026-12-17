import math

import numpy as np
import pytest

from bridge import load_config
from bridge.camera_geometry import camera_rotation, lens_remap, project_camera, remap_rgb


@pytest.mark.parametrize("name", ["front_left", "front_wide", "front_right", "rear_left", "rear_right", "front_tele"])
def test_calibrated_ray_markers_survive_pinhole_to_fisheye_reprojection(name):
    camera = load_config()["cameras"][name]
    size = (640, 360)
    source_x, source_y, fov = lens_remap(camera, size)
    assert np.isfinite(source_x).all() and np.isfinite(source_y).all()
    assert 0 <= source_x.min() <= source_x.max() < size[0]
    assert 0 <= source_y.min() <= source_y.max() < size[1]
    focal = size[0] / (2 * math.tan(math.radians(fov) / 2))
    theta = math.radians(camera["fov"]) * 0.4
    # A red marker on a known horizontal ray in the original pinhole render.
    source = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    v, u = np.indices(source.shape[:2])
    marker_x = size[0] / 2 + focal * math.tan(theta)
    marker_y = size[1] / 2
    source[(u - marker_x)**2 + (v - marker_y)**2 < 9] = [255, 50, 10]
    image = remap_rgb(source, source_x, source_y)
    # Independent analytical KB radial formula, including the measured principal point.
    k0, k1, k2, k3 = camera["kannala_brandt"]
    radius = theta + k0 * theta**3 + k1 * theta**5 + k2 * theta**7 + k3 * theta**9
    expected_x = (camera["principal_point_px"][0] + camera["focal_length_px"] * radius) / 3
    expected_y = camera["principal_point_px"][1] / 3
    weights = image[:, :, 0].astype(float)
    actual_x = (u * weights).sum() / weights.sum()
    actual_y = (v * weights).sum() / weights.sum()
    assert abs(actual_x - expected_x) < 1 and abs(actual_y - expected_y) < 1
    assert image.dtype == np.uint8 and image[:, :, 0].max() > 200


def test_projection_accounts_for_camera_roll_and_has_a_proper_rotation():
    camera = {"pitch": 3, "yaw": -66, "roll": 12, "fov": 90}
    rotation = camera_rotation(camera)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
    assert np.linalg.det(rotation) == pytest.approx(1)
    actor_ray = np.array([[10, 2, 1]]) @ rotation.T
    camera_ray = actor_ray @ rotation
    np.testing.assert_allclose(project_camera(camera_ray, camera, (640, 360)), [[384, 148]])


@pytest.mark.parametrize("camera", [load_config()["cameras"]["front_wide"],
                                    {"x": 1.5, "z": 1.6, "pitch": -5, "fov": 90}])
def test_ground_pixels_unproject_to_the_projected_ego_waypoints(camera):
    from bridge.camera_geometry import ground_points
    from bridge.video_composer import project_trajectory

    trajectory = [[6.0, 0.0], [12.0, 2.5], [25.0, -3.0], [40.0, 1.0]]
    pixels = project_trajectory(trajectory, camera, (1280, 720), -1.4)
    assert all(pixels)
    np.testing.assert_allclose(ground_points(np.array(pixels), camera, (1280, 720), -1.4), trajectory, atol=1e-3)


def test_pixels_above_the_horizon_have_no_ground_point():
    from bridge.camera_geometry import ground_points

    camera = {"x": 1.5, "z": 1.6, "fov": 90}
    assert np.isnan(ground_points(np.array([[640.0, 100.0]]), camera, (1280, 720), 0)).all()
