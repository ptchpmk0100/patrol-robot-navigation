"""Physical warehouse and synthetic sensor adapter for a differential rover."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco


STEP_S = 0.001
LIDAR_RAYS = 128
LIDAR_MAX_M = 6.0
DEFAULT_DELIVERY_GOAL = np.array([2.5, -3.0], dtype=float)


@dataclass(frozen=True)
class SensorFrame:
    timestamp: float
    wheel_delta: np.ndarray
    gyro_z: float
    lidar_angles: np.ndarray
    lidar_ranges: np.ndarray


def _box(name: str, x: float, y: float, sx: float, sy: float, z: float = 0.5) -> str:
    return (f'<geom name="{name}" type="box" pos="{x:.4f} {y:.4f} {z:.4f}" '
            f'size="{sx:.4f} {sy:.4f} {z:.4f}" rgba="0.42 0.60 0.72 1"/>')


def _warehouse_xml(seed: int, variant: str) -> str:
    if variant not in {"simple", "collision_probe"}:
        raise ValueError(f"warehouse variant not implemented: {variant}")
    rng = np.random.default_rng(seed)
    obstacles = [
        _box("wall_n", 0, 4.05, 4.05, 0.05),
        _box("wall_s", 0, -4.05, 4.05, 0.05),
        _box("wall_e", 4.05, 0, 0.05, 4.05),
        _box("wall_w", -4.05, 0, 0.05, 4.05),
    ]
    for row, y in enumerate((-1.25, 1.25)):
        for column, x in enumerate((-2.0, 0.0, 2.0)):
            jitter = rng.uniform(-0.08, 0.08, 2)
            obstacles.append(_box(f"rack_{row}_{column}", x + jitter[0],
                                  y + jitter[1], 0.36, 0.75))
    if variant == "collision_probe":
        obstacles.append(_box("blocker_probe", -2.25, -3.0, 0.12, 0.4))
    return f"""
<mujoco model="courier_warehouse">
  <option timestep="{STEP_S}" gravity="0 0 -9.81"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <default>
    <joint damping="0.05"/>
    <geom friction="1 0.005 0.0001" condim="3" solref="0.02 1"/>
  </default>
  <worldbody>
    <light pos="0 0 10" dir="0 0 -1" diffuse="1 1 1"/>
    <camera name="overview" pos="0 -8 9" xyaxes="1 0 0 0 0.74 0.67" fovy="55"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.42 0.46 0.50 1"/>
    {''.join(obstacles)}
    <body name="rover" pos="0 0 0.13">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      <joint name="yaw" type="hinge" axis="0 0 1"/>
      <geom name="rover_chassis" type="box" size="0.18 0.13 0.04"
            mass="2" rgba="0.95 0.56 0.16 1"/>
      <body name="left" pos="0 0.17 -0.07">
        <joint name="left_wheel" axis="0 1 0"/>
        <geom name="rover_left_wheel" type="cylinder" size="0.07 0.025"
              euler="90 0 0" mass="0.2" rgba="0.08 0.08 0.08 1"/>
      </body>
      <body name="right" pos="0 -0.17 -0.07">
        <joint name="right_wheel" axis="0 1 0"/>
        <geom name="rover_right_wheel" type="cylinder" size="0.07 0.025"
              euler="90 0 0" mass="0.2" rgba="0.08 0.08 0.08 1"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="left_motor" joint="left_wheel" kv="1"/>
    <velocity name="right_motor" joint="right_wheel" kv="1"/>
  </actuator>
</mujoco>
"""


class WarehouseWorld:
    """World truth stays here; navigation receives only SensorFrame values."""

    def __init__(self, *, seed: int, variant: str) -> None:
        self.model = mujoco.MjModel.from_xml_string(_warehouse_xml(seed, variant))
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:3] = (-3.0, -3.0, 0.0)
        mujoco.mj_forward(self.model, self.data)
        self.obstacle_contact_count = 0
        self.delivery_goal = DEFAULT_DELIVERY_GOAL.copy()
        self._last_wheels = self.data.qpos[3:5].copy()
        self._sensor_rng = np.random.default_rng(seed + 10_000)
        self._obstacle_geom_ids = {
            geom for geom in range(self.model.ngeom)
            if (self.model.geom(geom).name or "").startswith(("wall_", "rack_", "blocker_"))
        }
        self._rover_geom_ids = {
            geom for geom in range(self.model.ngeom)
            if (self.model.geom(geom).name or "").startswith("rover_")
        }

    def drive(self, *, left: float, right: float, seconds: float) -> None:
        steps = round(seconds / STEP_S)
        if (seconds <= 0 or not np.isfinite([left, right, seconds]).all()
                or not math.isclose(steps * STEP_S, seconds, abs_tol=1e-9)):
            raise ValueError("wheel commands must be finite and duration positive timestep multiple")
        self.data.ctrl[:] = (left, right)
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)
            if any((contact.geom1 in self._obstacle_geom_ids and
                    contact.geom2 in self._rover_geom_ids) or
                   (contact.geom2 in self._obstacle_geom_ids and
                    contact.geom1 in self._rover_geom_ids)
                   for contact in self.data.contact):
                self.obstacle_contact_count += 1
        if not np.isfinite(self.data.qpos).all():
            raise RuntimeError("warehouse rover state became non-finite")

    def observe(self) -> SensorFrame:
        angles = np.linspace(-math.pi, math.pi, LIDAR_RAYS, endpoint=False)
        bearings = angles + float(self.data.qpos[2])
        vectors = np.column_stack((np.cos(bearings), np.sin(bearings),
                                   np.zeros(LIDAR_RAYS))).astype(np.float64).ravel()
        distances = np.empty(LIDAR_RAYS, dtype=np.float64)
        geom_ids = np.empty(LIDAR_RAYS, dtype=np.int32)
        origin = np.array([*self.data.qpos[:2], 0.18], dtype=np.float64)
        body_id = self.model.body("rover").id
        mujoco.mj_multiRay(self.model, self.data, origin, vectors, None, True,
                           body_id, geom_ids, distances, None,
                           LIDAR_RAYS, LIDAR_MAX_M)
        distances = np.where(distances < 0, LIDAR_MAX_M, distances)
        wheels = self.data.qpos[3:5].copy()
        wheel_delta = 1.03 * (wheels - self._last_wheels)
        if self.data.time > 0:
            wheel_delta += self._sensor_rng.normal(0, 0.0002, size=2)
        frame = SensorFrame(float(self.data.time), wheel_delta,
                            float(self.data.qvel[2]), angles.copy(), distances)
        self._last_wheels = wheels
        return frame

    def render_rgb(self, *, width: int, height: int) -> np.ndarray:
        with mujoco.Renderer(self.model, height=height, width=width) as renderer:
            renderer.update_scene(self.data, camera="overview")
            return renderer.render().copy()

    def true_clearance(self) -> float:
        """Evaluator-only distance from rover footprint to physical obstacles."""
        center = self.data.qpos[:2]
        footprint_radius = math.hypot(0.18, 0.13)
        distances = []
        for geom_id in self._obstacle_geom_ids:
            offset = np.abs(center - self.data.geom_xpos[geom_id, :2])
            excess = np.maximum(offset - self.model.geom_size[geom_id, :2], 0)
            distances.append(float(np.linalg.norm(excess)) - footprint_radius)
        return min(distances)

    def truth_grid(self, *, origin: np.ndarray, resolution: float,
                   shape: tuple[int, int]) -> np.ndarray:
        """Evaluator-only raster of physical LiDAR-visible obstacle surfaces."""
        rows, columns = np.indices(shape)
        x = float(origin[0]) + (columns + 0.5) * resolution
        y = float(origin[1]) + (rows + 0.5) * resolution
        occupied = np.zeros(shape, dtype=bool)
        for geom_id in self._obstacle_geom_ids:
            center = self.data.geom_xpos[geom_id, :2]
            size = self.model.geom_size[geom_id, :2]
            dx = np.abs(x - center[0]) - size[0]
            dy = np.abs(y - center[1]) - size[1]
            near_surface = ((np.abs(dx) <= resolution) & (dy <= resolution)) | (
                (np.abs(dy) <= resolution) & (dx <= resolution))
            occupied |= near_surface
        return occupied.astype(np.int8)
