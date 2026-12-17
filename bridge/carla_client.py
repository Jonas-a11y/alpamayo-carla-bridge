"""CARLA client wrapper — connection, world setup, ego-vehicle spawning."""

from __future__ import annotations

import logging
import math
import random
from typing import TYPE_CHECKING, Any, Dict, Optional

if TYPE_CHECKING:
    import carla

logger = logging.getLogger(__name__)


class CarlaClient:
    """Manages the connection to the CARLA server and the ego vehicle lifecycle.

    Attributes:
        client: The underlying ``carla.Client`` instance.
        world: The active ``carla.World``.
        vehicle: The spawned ego vehicle actor (or ``None``).
        collision_sensor: Attached collision sensor (or ``None``).
        crashed: Set to ``True`` when a collision is detected.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialise with configuration but do **not** connect yet.

        Args:
            config: Full parsed config dict (expects ``carla`` and ``vehicle`` keys).
        """
        self._cfg_carla = config["carla"]
        self._cfg_vehicle = config["vehicle"]
        self.initial_speed_kmh = float(self._cfg_vehicle.get("initial_speed_kmh", 0.0))
        max_speed_kmh = config.get("controller", {}).get("target_speed_kmh", 30.0)
        if not math.isfinite(self.initial_speed_kmh) or not 0 <= self.initial_speed_kmh <= max_speed_kmh:
            raise ValueError("vehicle.initial_speed_kmh must be finite, nonnegative and no greater than controller.target_speed_kmh")
        self.client: Optional[carla.Client] = None
        self.world: Optional[carla.World] = None
        self.vehicle: Optional[carla.Actor] = None
        self.collision_sensor: Optional[carla.Actor] = None
        self.crashed: bool = False
        # Sensor callbacks append (type_id, actor id, frame) and lane-marking type lists for metrics.
        self.collision_events: list[tuple[str, int, int]] = []
        self.lane_invasion_events: list[list[str]] = []
        self._original_settings: Optional[carla.WorldSettings] = None
        self._actors_to_destroy: list[carla.Actor] = []

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def connect(self) -> carla.World:
        """Connect and load the requested world, or reuse it when ``world`` is ``None``.

        Returns:
            The ``carla.World`` handle.
        """
        import carla

        self.crashed = False
        self.collision_events = []
        self.lane_invasion_events = []
        host = self._cfg_carla["host"]
        port = self._cfg_carla["port"]
        timeout = self._cfg_carla.get("timeout", 30)

        logger.info("Connecting to CARLA at %s:%d (timeout=%ds)…", host, port, timeout)
        self.client = carla.Client(host, port)
        self.client.set_timeout(float(timeout))

        target_world = self._cfg_carla.get("world", "Town03")
        self.world = self.client.get_world()
        current_map = self.world.get_map().name.split("/")[-1]
        if target_world is not None and target_world.split("/")[-1] != current_map:
            available = [m.split("/")[-1] for m in self.client.get_available_maps()]
            if target_world.split("/")[-1] not in available:
                logger.warning(
                    "Map '%s' not available (%s). Using current world.", target_world, available
                )
            else:
                logger.info("Loading world '%s'…", target_world)
                self.world = self.client.load_world(target_world)

        self._setup_sync_mode()
        logger.info("Connected. World: %s", self.world.get_map().name)
        return self.world

    # ------------------------------------------------------------------
    # Synchronous mode
    # ------------------------------------------------------------------

    def _setup_sync_mode(self) -> None:
        """Enable synchronous mode with a fixed time-step if configured."""
        if not self._cfg_carla.get("sync_mode", True):
            return

        self._original_settings = self.world.get_settings()
        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self._cfg_carla.get("fixed_delta", 0.1)
        self.world.apply_settings(settings)
        logger.info(
            "Synchronous mode ON (fixed_delta=%.3f s)",
            settings.fixed_delta_seconds,
        )

    # ------------------------------------------------------------------
    # Spawn ego vehicle
    # ------------------------------------------------------------------

    def spawn_vehicle(self) -> carla.Actor:
        """Spawn the ego vehicle at a random available spawn point.

        Returns:
            The spawned ``carla.Actor``.

        Raises:
            RuntimeError: If no spawn points are available or spawning fails.
        """
        bp_library = self.world.get_blueprint_library()
        bp_name = self._cfg_vehicle.get("blueprint", "vehicle.tesla.model3")
        bp = bp_library.find(bp_name)

        spawn_points = self.world.get_map().get_spawn_points()
        if not spawn_points:
            raise RuntimeError("No spawn points available on this map.")

        spawn_point = random.choice(spawn_points)
        logger.info(
            "Spawning '%s' at (%.1f, %.1f, %.1f)",
            bp_name,
            spawn_point.location.x,
            spawn_point.location.y,
            spawn_point.location.z,
        )

        self.vehicle = self.world.spawn_actor(bp, spawn_point)
        self._actors_to_destroy.append(self.vehicle)
        logger.info("Ego vehicle spawned: id=%d", self.vehicle.id)
        return self.vehicle

    # ------------------------------------------------------------------
    # Collision sensor
    # ------------------------------------------------------------------

    def attach_collision_sensor(self) -> carla.Actor:
        """Attach a collision sensor to the ego vehicle.

        Sets ``self.crashed = True`` upon any collision event.

        Returns:
            The collision sensor actor.

        Raises:
            RuntimeError: If no vehicle has been spawned yet.
        """
        import carla

        if self.vehicle is None:
            raise RuntimeError("Spawn the vehicle before attaching sensors.")

        bp = self.world.get_blueprint_library().find("sensor.other.collision")
        transform = carla.Transform(carla.Location(x=0, y=0, z=0))
        self.collision_sensor = self.world.spawn_actor(bp, transform, attach_to=self.vehicle)
        self._actors_to_destroy.append(self.collision_sensor)

        def _on_collision(event: carla.SensorData) -> None:  # type: ignore[override]
            other = event.other_actor
            logger.warning("COLLISION with %s (id=%d)", other.type_id, other.id)
            self.crashed = True
            self.collision_events.append((other.type_id, other.id, event.frame))

        self.collision_sensor.listen(_on_collision)
        logger.info("Collision sensor attached.")
        return self.collision_sensor

    def attach_lane_invasion_sensor(self) -> carla.Actor:
        """Record the marking types of every lane invasion for the run metrics."""
        import carla

        bp = self.world.get_blueprint_library().find("sensor.other.lane_invasion")
        sensor = self.world.spawn_actor(bp, carla.Transform(carla.Location(x=0, y=0, z=0)), attach_to=self.vehicle)
        self._actors_to_destroy.append(sensor)
        sensor.listen(lambda event: self.lane_invasion_events.append(
            [str(marking.type) for marking in event.crossed_lane_markings]))
        return sensor

    # ------------------------------------------------------------------
    # World tick helper
    # ------------------------------------------------------------------

    def tick(self) -> int:
        """Advance the CARLA world by one simulation step.

        Returns:
            The frame number after the tick.
        """
        return self.world.tick()

    # ------------------------------------------------------------------
    # Spawn point info (for metadata)
    # ------------------------------------------------------------------

    def get_spawn_transform(self) -> Dict[str, float]:
        """Return the ego vehicle's current transform as a plain dict.

        Returns:
            Dict with keys ``x, y, z, yaw, pitch, roll``.
        """
        t = self.vehicle.get_transform()
        return {
            "x": t.location.x,
            "y": t.location.y,
            "z": t.location.z,
            "yaw": t.rotation.yaw,
            "pitch": t.rotation.pitch,
            "roll": t.rotation.roll,
        }

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def destroy(self) -> None:
        """Destroy all spawned actors and restore world settings."""
        logger.info("Cleaning up %d actors…", len(self._actors_to_destroy))
        for actor in reversed(self._actors_to_destroy):
            try:
                if actor.is_alive:
                    actor.destroy()
            except Exception as exc:
                logger.debug("Could not destroy actor %s: %s", actor.id, exc)
        self._actors_to_destroy.clear()

        if self._original_settings is not None and self.world is not None:
            try:
                self.world.apply_settings(self._original_settings)
                logger.info("Original world settings restored.")
            except Exception as exc:
                logger.debug("Could not restore settings: %s", exc)
