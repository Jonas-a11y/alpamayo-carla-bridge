"""CARLA rotations and the published rig's Kannala-Brandt lens geometry."""

import math

import numpy as np


def camera_rotation(camera: dict) -> np.ndarray:
    pitch, yaw, roll = map(math.radians, (camera.get("pitch", 0), camera.get("yaw", 0), camera.get("roll", 0)))
    cp, sp, cy, sy, cr, sr = math.cos(pitch), math.sin(pitch), math.cos(yaw), math.sin(yaw), math.cos(roll), math.sin(roll)
    return np.array([[cp * cy, cy * sp * sr - sy * cr, -cy * sp * cr - sy * sr],
                     [cp * sy, sy * sp * sr + cy * cr, -sy * sp * cr + cy * sr],
                     [sp, -cp * sr, cp * cr]])


def _lens_radius(theta: np.ndarray, coefficients: list) -> np.ndarray:
    k0, k1, k2, k3 = coefficients
    t2 = theta * theta
    return theta * (1 + t2 * (k0 + t2 * (k1 + t2 * (k2 + t2 * k3))))


def project_camera(local: np.ndarray, camera: dict, image_size: tuple[int, int]) -> np.ndarray:
    """Project forward/right/up camera rays to pixels in the saved lens image."""
    width, height = image_size
    depth, right, up = local.T
    if "kannala_brandt" not in camera:
        focal = width / (2 * math.tan(math.radians(camera.get("fov", 90)) / 2))
        return np.column_stack((width / 2 + focal * right / depth, height / 2 - focal * up / depth))
    radius = np.hypot(right, up)
    theta = np.arctan2(radius, depth)
    scale = np.divide(_lens_radius(theta, camera["kannala_brandt"]), radius,
                      out=np.zeros_like(radius), where=radius > 0)
    fx = camera["focal_length_px"] * width / 1920
    fy = camera["focal_length_px"] * height / 1080
    cx, cy = camera["principal_point_px"]
    return np.column_stack((cx * width / 1920 + fx * right * scale,
                            cy * height / 1080 - fy * up * scale))


def _undistort(u: np.ndarray, v: np.ndarray, camera: dict, image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return pinhole right/depth and down/depth for calibrated lens pixels (Newton inverse)."""
    width, height = image_size
    cx, cy = camera["principal_point_px"]
    x = (u - cx * width / 1920) / (camera["focal_length_px"] * width / 1920)
    y = (v - cy * height / 1080) / (camera["focal_length_px"] * height / 1080)
    radius = np.hypot(x, y)
    theta = radius.copy()
    k0, k1, k2, k3 = camera["kannala_brandt"]
    for _ in range(10):
        t2 = theta * theta
        derivative = 1 + t2 * (3 * k0 + t2 * (5 * k1 + t2 * (7 * k2 + t2 * 9 * k3)))
        theta -= (_lens_radius(theta, camera["kannala_brandt"]) - radius) / derivative
    scale = np.divide(np.tan(theta), radius, out=np.ones_like(radius), where=radius > 0)
    return x * scale, y * scale


def ground_points(pixels: np.ndarray, camera: dict, image_size: tuple[int, int], ego_origin_x: float) -> np.ndarray:
    """Intersect pixel rays with the actor's ground plane; return ego forward/left metres.

    Inverse of the trajectory overlay projection, under the same flat-road
    assumption. Rays that do not hit the ground in front of the camera are NaN.
    """
    u, v = np.asarray(pixels, dtype=float).T
    if "kannala_brandt" in camera:
        right, down = _undistort(u, v, camera, image_size)
    else:
        width, height = image_size
        focal = width / (2 * math.tan(math.radians(camera.get("fov", 90)) / 2))
        right, down = (u - width / 2) / focal, (v - height / 2) / focal
    rays = np.column_stack((np.ones_like(right), right, -down)) @ camera_rotation(camera).T
    position = np.array([camera.get("x", 1.5), camera.get("y", 0), camera.get("z", 1.6)])
    with np.errstate(divide="ignore", invalid="ignore"):
        distance = np.where(rays[:, 2] < 0, -position[2] / rays[:, 2], np.nan)
    ground = position + rays * distance[:, None]
    return np.column_stack((ground[:, 0] - ego_origin_x, -ground[:, 1]))


def lens_remap(camera: dict, image_size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, float]:
    """Map a calibrated fisheye image to a wide-enough CARLA pinhole render.

    The inverse polynomial is solved once per camera. The render FOV includes
    corner rays as well as horizontal/vertical edges; callbacks only interpolate.
    """
    width, height = image_size
    v, u = np.indices((height, width), dtype=np.float32)
    x, y = _undistort(u, v, camera, image_size)
    half_fov_tan = max(float(np.abs(x).max()), float(np.abs(y).max()) * width / height) * 1.01
    fov = math.degrees(2 * math.atan(half_fov_tan))
    focal = width / (2 * half_fov_tan)
    return width / 2 + focal * x, height / 2 + focal * y, fov


def remap_rgb(rgb: np.ndarray, source_x: np.ndarray, source_y: np.ndarray) -> np.ndarray:
    """Bilinearly sample the pinhole render without a separate image dependency."""
    height, width = rgb.shape[:2]
    x = np.clip(source_x, 0, width - 1)
    y = np.clip(source_y, 0, height - 1)
    x0, y0 = x.astype(np.int32), y.astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    wx, wy = (x - x0)[..., None], (y - y0)[..., None]
    result = ((rgb[y0, x0] * (1 - wx) + rgb[y0, x1] * wx) * (1 - wy)
              + (rgb[y1, x0] * (1 - wx) + rgb[y1, x1] * wx) * wy)
    return np.rint(result).astype(np.uint8)
