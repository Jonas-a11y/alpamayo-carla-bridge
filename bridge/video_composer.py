"""Composite video renderer from recorded driving sessions.

Layout::

    ┌──────────────────────────────────────────────┐
    │ front_left  │  front_wide  │  front_right    │
    ├─────────────┬──────────────┬─────────────────┤
    │ rear_left   │  front_tele  │  rear_right     │
    ├─────────────┴──────────────┴─────────────────┤
    │ BEV Trajectory Map        │ Reasoning Trace  │
    │ blue=predicted            │ (typewriter)     │
    │ red=actual, green=ego     │                  │
    ├───────────────────────────┴──────────────────┤
    │ Status Bar: Speed │ Step X/60 │ Timer        │
    └──────────────────────────────────────────────┘
"""

from __future__ import annotations

import io
from itertools import groupby
import json
import logging
import math
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # Non-interactive backend — no display needed.
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .utils import ego_to_world
from .camera_geometry import camera_rotation, project_camera

logger = logging.getLogger(__name__)

# Colours (BGR for OpenCV, RGB for Pillow).
_BLUE_RGB = (60, 120, 255)
_RED_RGB = (255, 60, 60)
_GREEN_RGB = (60, 220, 60)
_WHITE_RGB = (255, 255, 255)
_DARK_BG_RGB = (30, 30, 35)
_STATUS_BG_RGB = (20, 20, 25)


def project_trajectory(
    trajectory: List[List[float]], camera: Dict[str, float],
    image_size: tuple[int, int], ego_origin_x: float,
) -> list[tuple[float, float] | None]:
    """Project ego-plane XY predictions into a CARLA RGB camera.

    Predictions use forward/left coordinates at the configured ego origin.
    CARLA camera extrinsics use forward/right/up at the actor origin.
    Points outside the viewport or a monotonic lens branch are omitted. Road height is assumed
    to follow the current ego plane; the bridge's XY output has no height.
    """
    if not trajectory:
        return []
    xy = np.asarray(trajectory)
    points = np.column_stack((xy[:, 0] + ego_origin_x, -xy[:, 1], np.zeros(len(xy))))
    position = [camera.get("x", 1.5), camera.get("y", 0), camera.get("z", 1.6)]
    local = (points - position) @ camera_rotation(camera)
    visible = local[:, 0] > 0.1
    if "kannala_brandt" in camera:
        theta2 = np.arctan2(np.hypot(local[:, 1], local[:, 2]), local[:, 0]) ** 2
        k0, k1, k2, k3 = camera["kannala_brandt"]
        # The tele polynomial folds outside calibration and can project those rays back into the image.
        visible &= 1 + theta2 * (3 * k0 + theta2 * (5 * k1 + theta2 * (7 * k2 + theta2 * 9 * k3))) > 0
    pixels = iter(project_camera(local[visible], camera, image_size))
    result = []
    for valid in visible:
        point = tuple(next(pixels)) if valid else None
        result.append(point if point is not None and 0 <= point[0] < image_size[0]
                      and 0 <= point[1] < image_size[1] else None)
    return result


def overlay_trajectory(
    img: Image.Image, trajectory: List[List[float]], camera: dict | None, ego_origin_x: float,
) -> Image.Image:
    """Draw a calibrated predicted path on an RGB image in place."""
    if not camera or not trajectory:
        return img
    pixels = project_trajectory(trajectory, camera, img.size, ego_origin_x)
    draw = ImageDraw.Draw(img)
    for visible, group in groupby(pixels, key=lambda point: point is not None):
        if visible:
            points = list(group)
            draw.line(points, fill=(0, 0, 0), width=8)
            draw.line(points, fill=(40, 230, 255), width=4)
    return img


def draw_detections(img: Image.Image, detections: List[dict]) -> Image.Image:
    """Draw recorded detector boxes, with label and flat-road distance, in place."""
    draw = ImageDraw.Draw(img)
    for detection in detections:
        x1, y1, x2, y2 = detection["box"]
        draw.rectangle((x1, y1, x2, y2), outline=(255, 200, 0), width=3)
        distance = f" {detection['ground_xy'][0]:.0f} m" if detection.get("ground_xy") else ""
        draw.text((x1 + 3, max(0, y1 - 14)), f"{detection['label']}{distance}", fill=(255, 200, 0))
    return img


class VideoComposer:
    """Reads a recording session directory and produces a composite MP4 video.

    Args:
        session_dir: Path to ``recordings/{session_id}/``.
        config: Full config dict (for video dimensions, FPS).
    """

    def __init__(
        self,
        session_dir: str | Path,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._session_dir = Path(session_dir)
        self._frames_dir = self._session_dir / "frames"
        self._data_path = self._session_dir / "data.jsonl"
        self._metadata_path = self._session_dir / "metadata.json"
        self._output_path = self._session_dir / "output.mp4"
        calibration = self._load_metadata().get("config", config or {})
        self._camera_config = calibration.get("cameras", {})
        self._ego_origin_x = calibration.get("vehicle", {}).get("rear_axle_x", 0.0)
        self._detector_camera = calibration.get("detector", {}).get("camera", "front_wide")

        rec_cfg = (config or {}).get("recording", {})
        self._width: int = rec_cfg.get("video_width", 1920)
        self._height: int = rec_cfg.get("video_height", 1080)
        self._fps: int = rec_cfg.get("fps", 10)

        # Try to load a nice font; fall back to default.
        self._font: Optional[ImageFont.FreeTypeFont] = None
        self._font_small: Optional[ImageFont.FreeTypeFont] = None
        _font_candidates = [
            # Windows
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            # Linux
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            # macOS
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        for font_path in _font_candidates:
            try:
                self._font = ImageFont.truetype(font_path, 20)
                self._font_small = ImageFont.truetype(font_path, 16)
                logger.debug("Using font: %s", font_path)
                break
            except (OSError, IOError):
                continue
        if self._font is None:
            logger.debug("No TrueType font found — using default bitmap font.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def compose(self) -> Path:
        """Read the recording and produce the composite video.

        Returns:
            Path to the output MP4 file.
        """
        records = self.load_records()
        if not records:
            logger.error("No records found in %s", self._data_path)
            raise FileNotFoundError(f"No data.jsonl in {self._session_dir}")

        logger.info(
            "Composing video: %d steps, %dx%d @ %d FPS",
            len(records),
            self._width,
            self._height,
            self._fps,
        )

        # Collect all actual positions for the full BEV plot.
        all_actual_positions: List[List[float]] = [
            r.get("actual_position", [0, 0]) for r in records
        ]
        world_predictions = []
        for record in records:
            state = record.get("ego_state", {})
            world_predictions.append([ego_to_world(x, y, state.get("x", 0), state.get("y", 0),
                                      math.radians(state.get("yaw", 0)))
                                      for x, y in record.get("control_trajectory", record.get("predicted_trajectory", []))])
        positions = np.asarray(all_actual_positions + [p for path in world_predictions for p in path])
        self._bev_bounds = (positions.min(axis=0) - 2, positions.max(axis=0) + 2)
        self._start_timestamp_us = records[0].get("ego_state", {}).get("timestamp_us", 0)

        # Write frames to a temp directory and encode with ffmpeg.
        with tempfile.TemporaryDirectory() as tmpdir:
            started = time.monotonic()
            for idx, record in enumerate(records):
                frame = self._render_frame(record, idx, len(records), all_actual_positions, world_predictions[idx])
                out_path = Path(tmpdir) / f"frame_{idx:05d}.png"
                frame.save(str(out_path))
                completed = idx + 1
                if completed == 1 or completed % 5 == 0 or completed == len(records):
                    elapsed = time.monotonic() - started
                    logger.info("Rendered %d/%d frames (%.0f%%) | %.0fs elapsed, ETA ~%.0fs",
                                completed, len(records), completed / len(records) * 100,
                                elapsed, elapsed / completed * (len(records) - completed))

            self._encode_video(tmpdir)

        logger.info("Video written: %s", self._output_path)
        return self._output_path

    # ------------------------------------------------------------------
    # Frame rendering
    # ------------------------------------------------------------------

    def _render_frame(
        self,
        record: Dict[str, Any],
        frame_idx: int,
        total_frames: int,
        all_actual_positions: List[List[float]],
        predicted_world: List[tuple[float, float]],
    ) -> Image.Image:
        """Render a single composite frame.

        Args:
            record: Parsed JSONL record for this step.
            frame_idx: Zero-based frame index.
            total_frames: Total number of frames.
            all_actual_positions: All actual positions for BEV history.
            predicted_world: This frame's prediction in CARLA world coordinates.

        Returns:
            A PIL Image of size ``(width, height)``.
        """
        canvas = Image.new("RGB", (self._width, self._height), _DARK_BG_RGB)
        step = record.get("step", frame_idx + 1)

        row_h = int(self._height / 3)
        row4_h = int(self._height * 0.09)
        row3_h = self._height - 2 * row_h - row4_h
        six_cameras = "rear_left" in self._camera_config
        names = (["front_left", "front_wide", "front_right", "rear_left", "front_tele", "rear_right"]
                 if six_cameras else ["front_wide", "front_tele", "front_left", "front_right"])
        columns = 3 if six_cameras else 2
        cam_w = self._width // columns
        for i, cam_name in enumerate(names):
            x, y = (i % columns) * cam_w, (i // columns) * row_h
            cam_img = self._load_frame_image(step, cam_name)
            if cam_img is not None:
                if cam_name in ("front_wide", "front_tele"):
                    cam_img = self._overlay_trajectory(cam_img, record, cam_name)
                if cam_name == self._detector_camera:
                    cam_img = draw_detections(cam_img, record.get("detections", []))
                cam_img = ImageOps.pad(cam_img, (cam_w, row_h),
                                      method=Image.Resampling.LANCZOS, color=_DARK_BG_RGB)
                canvas.paste(cam_img, (x, y))
            label = cam_name.replace("_", " ").upper()
            if cam_name in ("front_wide", "front_tele"):
                label += " | control path"
            self._draw_label(canvas, label, x + 5, y + 3)

        # Row 3: BEV and reasoning
        y3 = 2 * row_h
        bev_w = int(self._width * 0.35)
        reason_w = self._width - bev_w

        bev_img = self._render_bev(
            predicted_world,
            all_actual_positions[: frame_idx + 1],
            record.get("ego_state", {}),
            bev_w,
            row3_h,
        )
        canvas.paste(bev_img, (0, y3))

        reason_img = self._render_reasoning(
            record.get("reasoning_trace", ""),
            reason_w,
            row3_h,
        )
        canvas.paste(reason_img, (bev_w, y3))

        # Row 4: Status bar
        y4 = y3 + row3_h
        status_img = self._render_status_bar(
            record.get("ego_state", {}),
            step,
            total_frames,
            (record.get("ego_state", {}).get("timestamp_us", self._start_timestamp_us) - self._start_timestamp_us) / 1e6,
            self._width,
            row4_h,
            record.get("control", {}),
            record.get("desired_speed_kmh"),
            record.get("nav_text", ""),
            record.get("safety_override", False),
        )
        canvas.paste(status_img, (0, y4))

        return canvas

    # ------------------------------------------------------------------
    # Sub-renderers
    # ------------------------------------------------------------------

    def _overlay_trajectory(self, img: Image.Image, record: dict, camera_name: str) -> Image.Image:
        return overlay_trajectory(img, record.get("control_trajectory", record.get("predicted_trajectory", [])),
                                  self._camera_config.get(camera_name), self._ego_origin_x)

    def _load_frame_image(self, step: int, cam_name: str) -> Optional[Image.Image]:
        """Load a saved camera frame JPEG.

        Args:
            step: Step number.
            cam_name: Camera name.

        Returns:
            PIL Image or None if not found.
        """
        path = self._frames_dir / f"step_{step:04d}_{cam_name}.jpg"
        if path.exists():
            return Image.open(path).convert("RGB")
        return None

    def _render_bev(
        self,
        predicted_world: List[tuple[float, float]],
        actual_positions: List[List[float]],
        ego_state: Dict[str, float],
        width: int,
        height: int,
    ) -> Image.Image:
        """Render a bird's-eye-view trajectory map using matplotlib.

        Args:
            predicted_world: Predicted waypoints in CARLA world coordinates.
            actual_positions: Historical actual positions in world frame.
            ego_state: Current ego state dict.
            width: Output pixel width.
            height: Output pixel height.

        Returns:
            PIL Image of the BEV plot.
        """
        dpi = 100
        fig_w = width / dpi
        fig_h = height / dpi
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
        fig.patch.set_facecolor("#1e1e23")
        ax.set_facecolor("#1e1e23")

        # Actual path (world frame — plot as-is).
        if actual_positions:
            xs = [p[0] for p in actual_positions]
            ys = [p[1] for p in actual_positions]
            ax.plot(xs, ys, color="#ff3c3c", linewidth=1.5, alpha=0.8, label="Actual")

        # Current ego position.
        ego_x = ego_state.get("x", 0)
        ego_y = ego_state.get("y", 0)
        ax.scatter([ego_x], [ego_y], color="#3cdc3c", s=80, zorder=5, label="Ego")

        if predicted_world:
            pred_xs, pred_ys = zip(*predicted_world)
            ax.plot(pred_xs, pred_ys, color="#3c78ff", linewidth=2, alpha=0.9, label="Predicted")

        ax.legend(fontsize=8, loc="upper left", facecolor="#2a2a30", edgecolor="gray", labelcolor="white")
        ax.tick_params(colors="gray", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("gray")
        ax.set_title("Bird's Eye View | fixed scale", color="white", fontsize=10)
        lower, upper = self._bev_bounds
        ax.set_xlim(lower[0], upper[0])
        ax.set_ylim(lower[1], upper[1])
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("World X (m)", color="gray", fontsize=7)
        ax.set_ylabel("World Y (m)", color="gray", fontsize=7)
        ax.grid(True, alpha=0.2, color="gray")

        buf = io.BytesIO()
        fig.tight_layout(pad=0.4)
        fig.savefig(buf, format="png")
        plt.close(fig)
        buf.seek(0)
        img = Image.open(buf).convert("RGB").resize((width, height), Image.LANCZOS)
        return img

    def _render_reasoning(self, text: str, width: int, height: int) -> Image.Image:
        """Render the reasoning trace panel with semi-transparent background.

        Args:
            text: Reasoning text string.
            width: Pixel width.
            height: Pixel height.

        Returns:
            PIL Image.
        """
        img = Image.new("RGB", (width, height), (25, 25, 30))
        draw = ImageDraw.Draw(img)

        # Title
        font = self._font or ImageFont.load_default()
        font_small = self._font_small or ImageFont.load_default()

        draw.text((10, 8), "Reasoning Trace", fill=_WHITE_RGB, font=font)

        # Typewriter-style text (wrap manually).
        margin = 10
        y_offset = 35
        max_chars_per_line = max(1, (width - 2 * margin) // 9)  # rough estimate

        # Simple word wrap.
        words = text.split()
        lines: List[str] = []
        current_line = ""
        for word in words:
            if len(current_line) + len(word) + 1 <= max_chars_per_line:
                current_line = f"{current_line} {word}" if current_line else word
            else:
                if current_line:
                    lines.append(current_line)
                current_line = word
        if current_line:
            lines.append(current_line)

        for line in lines:
            if y_offset + 20 > height - 10:
                draw.text((margin, y_offset), "…", fill=(180, 180, 180), font=font_small)
                break
            draw.text((margin, y_offset), line, fill=(200, 200, 210), font=font_small)
            y_offset += 20

        return img

    def _render_status_bar(
        self,
        ego_state: Dict[str, float],
        step: int,
        total_steps: int,
        elapsed: float,
        width: int,
        height: int,
        control: Dict[str, float],
        desired_speed_kmh: float | None,
        nav_text: str = "",
        safety_override: bool = False,
    ) -> Image.Image:
        """Render the bottom status bar.

        Args:
            ego_state: Current ego state.
            step: Current step number.
            total_steps: Total steps in the recording.
            elapsed: Simulation seconds since the first recorded frame.
            width: Pixel width.
            height: Pixel height.
            control: Recorded throttle, steering and brake.
            desired_speed_kmh: Recorded near-term controller target, when available.
            nav_text: Navigation instruction given to the model for this step.
            safety_override: Whether the safety monitor replaced the model's control.

        Returns:
            PIL Image.
        """
        img = Image.new("RGB", (width, height), _STATUS_BG_RGB)
        draw = ImageDraw.Draw(img)
        font = self._font or ImageFont.load_default()

        speed = ego_state.get("speed_kmh", 0.0)
        target = f"{desired_speed_kmh:.2f}" if desired_speed_kmh is not None else "n/a"
        draw.text((20, 8), f"Speed: {speed:.2f} km/h | Target: {target} km/h | "
                  f"Step: {step}/{total_steps} | Sim: {elapsed:.1f}s", fill=_WHITE_RGB, font=font)
        draw.text((20, 32), f"Throttle: {control.get('throttle', 0):.3f} | "
                  f"Steer: {control.get('steer', 0):+.3f} | Brake: {control.get('brake', 0):.3f}",
                  fill=_WHITE_RGB, font=self._font_small or ImageFont.load_default())
        if nav_text or safety_override:
            text = f"Nav: {nav_text}" if nav_text else ""
            if safety_override:
                text += " | SAFETY BRAKE" if text else "SAFETY BRAKE"
            draw.text((20, 56), text, fill=_RED_RGB if safety_override else _WHITE_RGB,
                      font=self._font_small or ImageFont.load_default())

        return img

    # ------------------------------------------------------------------
    # Label helper
    # ------------------------------------------------------------------

    def _draw_label(
        self,
        canvas: Image.Image,
        text: str,
        x: int,
        y: int,
    ) -> None:
        """Keep camera labels readable over bright road images."""
        draw = ImageDraw.Draw(canvas)
        font = self._font_small or ImageFont.load_default()
        left, top, right, bottom = draw.textbbox((x, y), text, font=font)
        draw.rectangle((left - 2, top - 2, right + 2, bottom + 2), fill=_DARK_BG_RGB)
        draw.text((x, y), text, fill=(220, 220, 220), font=font)

    # ------------------------------------------------------------------
    # Data loading
    # ------------------------------------------------------------------

    def load_records(self) -> List[Dict[str, Any]]:
        """Read completed records, retaining the prefix after an interrupted write."""
        if not self._data_path.exists():
            return []
        records: List[Dict[str, Any]] = []
        with open(self._data_path) as f:
            for line in f:
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        if line.endswith("\n"):
                            raise
                        logger.warning("Ignoring unfinished final record in %s", self._data_path)
        return records

    def _load_metadata(self) -> Dict[str, Any]:
        """Load the session metadata."""
        if not self._metadata_path.exists():
            return {}
        with open(self._metadata_path) as f:
            return json.load(f)

    # ------------------------------------------------------------------
    # Video encoding
    # ------------------------------------------------------------------

    def _encode_video(self, frames_dir: str) -> None:
        """Encode PNG frames into an H.264 MP4 via ffmpeg.

        Args:
            frames_dir: Directory containing ``frame_XXXXX.png`` files.
        """
        # Use Path / operator for cross-platform path separators.
        input_pattern = str(Path(frames_dir) / "frame_%05d.png")
        cmd = [
            "ffmpeg",
            "-y",
            "-framerate", str(self._fps),
            "-i", input_pattern,
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-preset", "medium",
            "-crf", "20",
            str(self._output_path),
        ]
        logger.info("Running ffmpeg: %s", " ".join(cmd))
        # On Windows, suppress the ffmpeg console window.
        kwargs: Dict[str, Any] = {"capture_output": True, "text": True}
        import platform
        if platform.system() == "Windows":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW  # type: ignore[attr-defined]
        result = subprocess.run(cmd, **kwargs)  # noqa: S603
        if result.returncode != 0:
            logger.error("ffmpeg stderr: %s", result.stderr)
            raise RuntimeError(f"ffmpeg failed (rc={result.returncode}): {result.stderr[:500]}")
