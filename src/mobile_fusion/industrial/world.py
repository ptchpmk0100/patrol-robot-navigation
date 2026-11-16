"""Physical industrial warehouse probe and sensor-only AMR observations."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco


STEP_S = 0.002
# Exact clearance is measured for obstacles whose centre-to-box proxy lies
# within this band of the nearest one (covers the 0.43 m chassis half-diagonal).
CLEARANCE_PREFILTER_M = 0.9
CLEARANCE_MAX_M = 5.0
# The traffic crossing at x=0 starts once the AMR's true x passes this line.
# -2.0 makes the vehicle cross ~1 m ahead of the AMR, which must yield (T13).
# Known limit: at -1.0 the AMR yields but later raises "LiDAR-blocked route".
TRAFFIC_TRIGGER_X = -2.0
LIDAR_RAYS = 128
LIDAR_MAX_M = 10.0
START_PICKUP = 1
SECURE_DECK = 2
START_UNLOAD = 3
INJECT_BLOCKAGE = 4


@dataclass(frozen=True)
class IndustrialSensorFrame:
    timestamp: float
    wheel_delta: np.ndarray
    gyro_z: float
    lidar_angles: np.ndarray
    lidar_ranges: np.ndarray
    station_ids: tuple[str, ...]
    station_ranges: np.ndarray
    station_bearings: np.ndarray
    dock_contact: bool
    load_mass: float


def _rack_xml(index: int, x: float, y: float) -> str:
    parts = [
        f'<geom name="rack_{index}_collider" type="box" pos="{x:.3f} {y:.3f} 1.0" '
        'size="0.65 0.42 1.0" rgba="0 0 0 0"/>'
    ]
    for dx in (-0.62, 0.62):
        for dy in (-0.4, 0.4):
            parts.append(
                f'<geom name="shelf_{index}_post_{dx}_{dy}" type="box" '
                f'pos="{x+dx:.3f} {y+dy:.3f} 1.0" size="0.025 0.025 1.0" '
                'material="steel" contype="0" conaffinity="0"/>'
            )
    for level, z in enumerate((0.45, 1.05, 1.7)):
        parts.append(
            f'<geom name="shelf_{index}_level_{level}" type="box" '
            f'pos="{x:.3f} {y:.3f} {z:.3f}" size="0.64 0.41 0.035" '
            'material="shelf" contype="0" conaffinity="0"/>'
        )
        for side in (-0.22, 0.22):
            parts.append(
                f'<geom name="shelf_{index}_box_{level}_{side}" type="box" '
                f'pos="{x+side:.3f} {y:.3f} {z+0.21:.3f}" '
                'size="0.17 0.29 0.17" material="carton" '
                'contype="0" conaffinity="0"/>'
            )
    return "".join(parts)


def _generated_obstacle_xml(layout) -> tuple[list[str], list[str]]:
    racks: list[str] = []
    pallets: list[str] = []
    for index, obstacle in enumerate(layout.to_dict()["obstacles"]):
        left, bottom, right, top = map(float, obstacle["bounds"])
        x, y = (left + right) / 2, (bottom + top) / 2
        half_x, half_y = (right - left) / 2, (top - bottom) / 2
        if obstacle.get("kind") == "pallet":
            pallets.append(
                f'<geom name="pallet_generated_{index}" type="box" '
                f'pos="{x:.3f} {y:.3f} 0.15" '
                f'size="{half_x:.3f} {half_y:.3f} 0.15" material="carton"/>'
            )
        else:
            racks.append(
                f'<geom name="rack_generated_{index}" type="box" '
                f'pos="{x:.3f} {y:.3f} 1.0" '
                f'size="{half_x:.3f} {half_y:.3f} 1.0" material="shelf"/>'
            )
    return racks, pallets


def _scene_xml(seed: int, scenario: str, layout=None) -> str:
    if scenario not in {"normal", "probe", "traffic", "blocked", "unreachable",
                        "loop", "alias", "slip", "dropout",
                        "unsafe_localization", "bad_dock", "lost_load",
                        "wrong_bay", "heldout", "generated"}:
        raise ValueError(f"industrial scenario not implemented: {scenario}")
    if (scenario == "generated") != (layout is not None):
        raise ValueError("generated scenario requires exactly one warehouse spec")
    traffic_active = scenario in {"traffic", "blocked"}
    traffic_x = -3.0 if scenario == "blocked" else 0.0
    traffic_y = -4.6 if traffic_active else 4.9
    barrier = ""
    if scenario == "unreachable":
        barrier = "".join(
            f'<geom name="pallet_barrier_{index}" type="box" '
            f'pos="0 {y:.2f} 0.45" size="0.45 0.75 0.45" material="carton"/>'
            for index, y in enumerate(np.arange(-5.25, 5.26, 1.5))
        )
    rng = np.random.default_rng(seed)
    if scenario == "slip":
        slip_hazard = (
            '<geom name="pallet_slip_hazard" type="box" pos="0 -2.50 0.15" '
            'size="0.15 0.08 0.15" material="carton"/>'
        )
    elif scenario == "heldout":
        # Two seed-jittered low pallets challenge the shortest routes to both
        # evaluated bays.  They are physical solids observed through LiDAR;
        # neither policy receives their generated poses.
        lower = rng.uniform([-0.08, -2.56], [0.08, -2.44])
        upper = rng.uniform([-0.08, 0.56], [0.08, 0.72])
        slip_hazard = (
            f'<geom name="pallet_heldout_lower" type="box" '
            f'pos="{lower[0]:.3f} {lower[1]:.3f} 0.15" '
            'size="0.15 0.08 0.15" material="carton"/>'
            f'<geom name="pallet_heldout_upper" type="box" '
            f'pos="{upper[0]:.3f} {upper[1]:.3f} 0.15" '
            'size="0.15 0.08 0.15" material="carton"/>'
        )
    else:
        slip_hazard = ""
    racks = []
    if layout is None:
        for row, y in enumerate((-2.0, 0.0, 2.0)):
            for column, x in enumerate((-4.5, -1.5, 1.5, 4.5)):
                jitter = rng.uniform(-0.08, 0.08, 2)
                racks.append(_rack_xml(row * 4 + column, x + jitter[0], y + jitter[1]))
    bays = []
    for name, y in (("a", -3.0), ("b", 0.0), ("c", 3.0)):
        bays.append(
            f'<geom name="conveyor_bay_{name}" type="box" pos="7.65 {y:.2f} 0.3" '
            'size="0.8 0.65 0.3" material="conveyor"/>'
            f'<geom name="conveyor_bay_{name}_belt" type="box" '
            f'pos="7.65 {y:.2f} 0.61" size="0.75 0.6 0.015" '
            'material="belt" contype="0" conaffinity="0"/>'
        )
    markings = []
    for y in (-4.0, 4.0):
        markings.append(
            f'<geom name="lane_mark_{int(y)}" type="box" pos="0 {y:.2f} 0.004" '
            'size="7.4 0.025 0.003" material="safety" '
            'contype="0" conaffinity="0"/>'
        )
    pallets = []
    if layout is None:
        for index, (x, y) in enumerate(((-5.7, 3.7), (-5.7, 4.65),
                                       (5.65, -4.5), (5.65, 4.5))):
            pallets.append(
                f'<geom name="pallet_{index}" type="box" pos="{x} {y} 0.13" '
                'size="0.55 0.45 0.13" material="carton"/>'
                f'<geom name="pallet_{index}_goods" type="box" '
                f'pos="{x} {y} 0.58" size="0.4 0.34 0.3" '
                'material="carton" contype="0" conaffinity="0"/>'
            )
    else:
        racks, pallets = _generated_obstacle_xml(layout)
    return f"""
<mujoco model="industrial_courier_probe">
  <option timestep="{STEP_S}" gravity="0 0 -9.81"/>
  <visual><global offwidth="1280" offheight="720"/></visual>
  <asset>
    <texture name="floor_tex" type="2d" builtin="checker" width="256" height="256"
             rgb1="0.33 0.36 0.38" rgb2="0.43 0.46 0.48"/>
    <material name="floor_mat" texture="floor_tex" texrepeat="12 8"/>
    <material name="steel" rgba="0.28 0.36 0.41 1"/>
    <material name="shelf" rgba="0.77 0.56 0.20 1"/>
    <material name="carton" rgba="0.65 0.43 0.24 1"/>
    <material name="conveyor" rgba="0.24 0.28 0.33 1"/>
    <material name="belt" rgba="0.12 0.14 0.16 1"/>
    <material name="safety" rgba="0.96 0.75 0.15 1"/>
  </asset>
  <default>
    <joint damping="0.08"/>
    <geom friction="1 0.005 0.0001" condim="3" solref="0.02 1"/>
  </default>
  <worldbody>
    <light pos="0 0 12" dir="0 0 -1" diffuse="1 1 1"/>
    <light pos="-6 3 9" dir="0 0 -1" diffuse="0.5 0.5 0.5"/>
    <camera name="overview" pos="0 -14 17" xyaxes="1 0 0 0 0.77 0.64" fovy="50"/>
    <geom name="floor" type="plane" size="10 7 0.1" material="floor_mat"/>
    <geom name="wall_n" type="box" pos="0 6.1 1.25" size="9.1 0.1 1.25" material="steel"/>
    <geom name="wall_s" type="box" pos="0 -6.1 1.25" size="9.1 0.1 1.25" material="steel"/>
    <geom name="wall_e" type="box" pos="9.1 0 1.25" size="0.1 6.1 1.25" material="steel"/>
    <geom name="wall_w" type="box" pos="-9.1 0 1.25" size="0.1 6.1 1.25" material="steel"/>
    {''.join(racks)}
    {''.join(pallets)}
    {barrier}
    {slip_hazard}
    {''.join(markings)}
    <site name="dock_pickup" pos="-7 -1.85 0.29" size="0.03" rgba="0.1 0.8 0.3 1"/>
    <site name="dock_depot" pos="-7 -4.0 0.29" size="0.03" rgba="0.1 0.8 0.3 1"/>
    <site name="dock_bay_a" pos="6.15 -3.0 0.29" size="0.03" rgba="0.1 0.8 0.3 1"/>
    <site name="dock_bay_b" pos="6.15 0.0 0.29" size="0.03" rgba="0.1 0.8 0.3 1"/>
    <site name="dock_bay_c" pos="6.15 3.0 0.29" size="0.03" rgba="0.1 0.8 0.3 1"/>
    <site name="drop_bay_a" pos="7.65 -3.0 0.73" size="0.03"/>
    <site name="drop_bay_b" pos="7.65 0.0 0.73" size="0.03"/>
    <site name="drop_bay_c" pos="7.65 3.0 0.73" size="0.03"/>
    <geom name="conveyor_pickup" type="box" pos="-7 0 0.3"
          size="0.8 1.2 0.3" material="conveyor"/>
    <geom name="conveyor_pickup_belt" type="box" pos="-7 0 0.61"
          size="0.75 1.15 0.015" material="belt" contype="0" conaffinity="0"/>
    {''.join(bays)}
    <body name="station_arm" pos="-6.15 -0.95 0.75">
      <geom name="arm_base" type="cylinder" pos="0 0 -0.475"
            size="0.18 0.275" material="steel"/>
      <geom name="arm_column" type="cylinder" pos="0 0 0.075"
            size="0.07 0.275" material="steel" contype="0" conaffinity="0"/>
      <body name="arm_upper" pos="0 0 0.35" gravcomp="1">
        <joint name="arm_shoulder" type="hinge" axis="0 0 1"/>
        <joint name="arm_lift" type="slide" axis="0 0 1" range="-0.55 0.1"/>
        <geom name="arm_upper_link" type="capsule" fromto="0 0 0 0 -0.75 0"
              size="0.07" mass="1.0" material="safety"
              contype="0" conaffinity="0"/>
        <body name="arm_forearm" pos="0 -0.75 0">
          <joint name="arm_elbow" type="hinge" axis="0 0 1"/>
          <geom name="arm_forearm_link" type="capsule" fromto="0 0 0 0 -0.65 0"
                size="0.055" mass="0.7" material="safety"
                contype="0" conaffinity="0"/>
          <body name="arm_tool" pos="0 -0.65 0">
            <geom name="arm_gripper" type="box" size="0.1 0.08 0.06"
                  mass="0.25" material="steel" contype="0" conaffinity="0"/>
          </body>
        </body>
      </body>
    </body>
    <body name="amr" pos="-7 -4 0.24">
      <joint name="amr_x" type="slide" axis="1 0 0"/>
      <joint name="amr_y" type="slide" axis="0 1 0"/>
      <joint name="amr_yaw" type="hinge" axis="0 0 1"/>
      <geom name="amr_chassis" type="box" size="0.35 0.25 0.1"
            mass="8" material="safety"/>
      <geom name="amr_deck" type="box" pos="0 0 0.13" size="0.31 0.23 0.035"
            mass="0.5" material="steel"/>
      <site name="deck_center" pos="0 0 0.29" size="0.02"/>
      <camera name="follow" pos="-1.5 0 1.1" xyaxes="0 1 0 0 0 1" fovy="68"/>
      <body name="unload_shuttle" pos="0 0 0.29">
        <joint name="shuttle_x" type="slide" axis="1 0 0" range="0 1.6"/>
        <joint name="shuttle_z" type="slide" axis="0 0 1" range="0 0.3"/>
        <geom name="shuttle_tray" type="box" size="0.19 0.22 0.012"
              mass="0.6" material="steel" group="5"
              contype="0" conaffinity="0"/>
      </body>
      <body name="amr_left_wheel" pos="0 0.29 -0.12">
        <joint name="amr_left_joint" axis="0 1 0"/>
        <geom name="amr_left_tire" type="cylinder" size="0.12 0.04"
              euler="90 0 0" mass="0.45" rgba="0.08 0.09 0.10 1"/>
      </body>
      <body name="amr_right_wheel" pos="0 -0.29 -0.12">
        <joint name="amr_right_joint" axis="0 1 0"/>
        <geom name="amr_right_tire" type="cylinder" size="0.12 0.04"
              euler="90 0 0" mass="0.45" rgba="0.08 0.09 0.10 1"/>
      </body>
    </body>
    <body name="parcel" pos="-7 0 0.73">
      <freejoint name="parcel_free"/>
      <geom name="parcel_box" type="box" size="0.16 0.2 0.11"
            mass="1.2" material="carton" group="5"/>
    </body>
    <body name="traffic_vehicle" pos="{traffic_x} {traffic_y} 0.35">
      <joint name="traffic_y" type="slide" axis="0 1 0" range="0 3.0"/>
      <geom name="traffic_body" type="box" size="0.5 0.32 0.35"
            mass="12" material="safety"/>
    </body>
    <body name="late_blocker" pos="0 -3.0 -1.5">
      <joint name="blocker_lift" type="slide" axis="0 0 1" range="0 1.85"/>
      <geom name="pallet_late_blocker" type="box" size="0.65 0.62 0.35"
            mass="18" material="carton"/>
    </body>
  </worldbody>
  <actuator>
    <velocity name="amr_left_motor" joint="amr_left_joint" kv="1.5"/>
    <velocity name="amr_right_motor" joint="amr_right_joint" kv="1.5"/>
    <position name="arm_shoulder_motor" joint="arm_shoulder" kp="320" kv="12"/>
    <position name="arm_elbow_motor" joint="arm_elbow" kp="320" kv="12"/>
    <position name="arm_lift_motor" joint="arm_lift" kp="500" kv="18"/>
    <position name="shuttle_x_motor" joint="shuttle_x" kp="500" kv="35"/>
    <position name="shuttle_z_motor" joint="shuttle_z" kp="500" kv="35"/>
    <position name="traffic_motor" joint="traffic_y" kp="200" kv="35"/>
    <position name="blocker_motor" joint="blocker_lift" kp="300" kv="40"/>
  </actuator>
  <equality>
    <weld name="arm_grasp" body1="arm_tool" body2="parcel"
          relpose="0 0 -0.13 1 0 0 0" active="false" solref="0.005 1"/>
    <weld name="deck_clamp" body1="amr" body2="parcel"
          relpose="0 0 0.29 1 0 0 0" active="false" solref="0.005 1"/>
    <weld name="shuttle_clamp" body1="unload_shuttle" body2="parcel"
          relpose="0 0 0 1 0 0 0" active="false" solref="0.005 1"/>
    <weld name="dock_latch" body1="amr"
          relpose="0 0 0 1 0 0 0" active="false" solref="0.005 1"/>
  </equality>
</mujoco>
"""


class IndustrialWorld:
    """MuJoCo truth stays here; the future AMR agent receives only frames."""

    def __init__(self, *, seed: int, scenario: str, layout=None) -> None:
        self._scenario = scenario
        self._lidar_height = 0.25 if scenario == "generated" else 0.55
        self.model = mujoco.MjModel.from_xml_string(_scene_xml(seed, scenario, layout))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self._last_wheels = np.array([
            self.data.joint("amr_left_joint").qpos[0],
            self.data.joint("amr_right_joint").qpos[0],
        ])
        self._sensor_rng = np.random.default_rng(seed + 20_000)
        self._pickup_started: float | None = None
        self._arm_start = self._arm_joints()
        self._arm_pick = np.zeros(3)
        self._arm_deck = np.zeros(3)
        self._grasped_at: float | None = None
        self._grasped = False
        self._secured = False
        self._secured_at: float | None = None
        self._unload_started: float | None = None
        self._unload_released = False
        self._released_at: float | None = None
        self._blockage_injected = False
        self._traffic_started_at: float | None = None
        self.prohibited_contact_count = 0
        self.min_true_clearance = math.inf
        self._amr_geoms = {i for i in range(self.model.ngeom)
                           if (self.model.geom(i).name or "").startswith("amr_")}
        self._forbidden_geoms = {i for i in range(self.model.ngeom)
                                 if (self.model.geom(i).name or "").startswith(
                                     ("rack_", "pallet_", "wall_", "conveyor_")) or
                                 (self.model.geom(i).name or "") == "traffic_body"}
        if scenario == "slip":
            self._clearance_geoms = {self.model.geom("pallet_slip_hazard").id}
        elif scenario == "heldout":
            self._clearance_geoms = {
                self.model.geom("pallet_heldout_lower").id,
                self.model.geom("pallet_heldout_upper").id,
            }
        else:
            self._clearance_geoms = self._forbidden_geoms
        self._amr_mask = np.zeros(self.model.ngeom, dtype=bool)
        self._amr_mask[list(self._amr_geoms)] = True
        self._forbidden_mask = np.zeros(self.model.ngeom, dtype=bool)
        self._forbidden_mask[list(self._forbidden_geoms)] = True
        self._clearance_ids = np.array(sorted(self._clearance_geoms), dtype=int)
        self._amr_collision_ids = np.array(
            sorted(i for i in self._amr_geoms if self.model.geom_contype[i] or
                   self.model.geom_conaffinity[i]), dtype=int)
        self._fromto = np.zeros(6)
        self._parcel_geom = self.model.geom("parcel_box").id
        self._blocker_geom = self.model.geom("pallet_late_blocker").id
        self.model.geom_contype[self._blocker_geom] = 0
        self.model.geom_conaffinity[self._blocker_geom] = 0

    def _arm_joints(self) -> np.ndarray:
        return np.array([self.data.joint(name).qpos[0] for name in
                         ("arm_shoulder", "arm_elbow", "arm_lift")])

    def _arm_ik(self, target: np.ndarray) -> np.ndarray:
        base = self.data.body("station_arm").xpos
        dx, dy = target[:2] - base[:2]
        upper, lower = 0.75, 0.65
        radius2 = dx * dx + dy * dy
        cosine = (radius2 - upper * upper - lower * lower) / (2 * upper * lower)
        if abs(cosine) > 1:
            raise ValueError("loading arm target is out of reach")
        elbow = math.acos(float(np.clip(cosine, -1, 1)))
        shoulder = (math.atan2(dy, dx) -
                    math.atan2(lower * math.sin(elbow), upper + lower * math.cos(elbow)) +
                    math.pi / 2)
        shoulder = (shoulder + math.pi) % (2 * math.pi) - math.pi
        lift = target[2] - (base[2] + 0.35)
        if not -0.55 <= lift <= 0.1:
            raise ValueError("loading arm lift target is out of reach")
        return np.array([shoulder, elbow, lift], dtype=float)

    def _activate_weld(self, name: str, body1: str,
                       body2: str = "parcel") -> None:
        """Capture the current relative pose before turning on a soft weld."""
        first = self.data.body(body1)
        second = self.data.body(0 if body2 == "world" else body2)
        inverse = np.asarray(first.xquat, dtype=float).copy()
        inverse[1:] *= -1
        relative_position = np.empty(3)
        relative_quaternion = np.empty(4)
        mujoco.mju_rotVecQuat(relative_position, second.xpos - first.xpos, inverse)
        mujoco.mju_mulQuat(relative_quaternion, inverse, second.xquat)
        eq_id = self.model.equality(name).id
        self.model.eq_data[eq_id, 3:6] = relative_position
        self.model.eq_data[eq_id, 6:10] = relative_quaternion
        self.data.eq_active[eq_id] = True

    def _at_dock(self, station: str) -> bool:
        delta = (self.data.body("amr").xpos[:2] -
                 self.data.site(f"dock_{station}").xpos[:2])
        return bool(np.linalg.norm(delta) < 0.15)

    @staticmethod
    def _ease(t: float) -> float:
        t = float(np.clip(t, 0, 1))
        return t * t * (3 - 2 * t)

    def _arm_control(self) -> None:
        if self._pickup_started is None:
            return
        elapsed = self.data.time - self._pickup_started
        if not self._grasped:
            blend = self._ease(elapsed / 2.3)
            target = (1 - blend) * self._arm_start + blend * self._arm_pick
            if elapsed >= 2.3:
                tool = self.data.body("arm_tool").xpos
                parcel = self.data.body("parcel").xpos
                if np.linalg.norm(tool - parcel - np.array([0, 0, 0.13])) < 0.18:
                    self._activate_weld("arm_grasp", "arm_tool")
                    self._grasped = True
                    self._grasped_at = float(self.data.time)
        else:
            transfer = self.data.time - self._grasped_at
            pick_high = self._arm_pick.copy()
            pick_high[2] = 0
            deck_high = self._arm_deck.copy()
            deck_high[2] = 0
            if transfer < 1.0:
                blend = self._ease(transfer / 1.0)
                target = (1 - blend) * self._arm_pick + blend * pick_high
            elif transfer < 4.0:
                blend = self._ease((transfer - 1.0) / 3.0)
                target = (1 - blend) * pick_high + blend * deck_high
            else:
                blend = self._ease((transfer - 4.0) / 2.2)
                target = (1 - blend) * deck_high + blend * self._arm_deck
        self.data.ctrl[2:5] = target

    def _shuttle_control(self) -> None:
        if self._unload_started is None:
            return
        if self._unload_released:
            blend = self._ease((self.data.time - self._released_at) / 2.0)
            self.data.ctrl[5:7] = (1.5 * (1 - blend), 0.22 * (1 - blend))
            return
        elapsed = self.data.time - self._unload_started
        if elapsed < 1.2:
            x = 0.0
            z = 0.24 * self._ease(elapsed / 1.2)
        elif elapsed < 4.5:
            x = 1.5 * self._ease((elapsed - 1.2) / 3.3)
            z = 0.24
        else:
            x = 1.5
            z = 0.22 + 0.02 * (1 - self._ease((elapsed - 4.5) / 1.5))
        self.data.ctrl[5:7] = (x, z)
        if elapsed >= 6.5:
            parcel = self.data.body("parcel").xpos
            station = self._unload_station
            drop = self.data.site(f"drop_{station}").xpos
            supported = (abs(parcel[0] - drop[0]) < 0.35 and
                         abs(parcel[1] - drop[1]) < 0.45 and
                         abs(parcel[2] - drop[2]) < 0.12)
            if supported:
                self.data.eq_active[self.model.equality("shuttle_clamp").id] = False
                self.data.eq_active[self.model.equality("dock_latch").id] = False
                self._unload_released = True
                self._released_at = float(self.data.time)
                self._secured = False

    def place_amr_at_station(self, station: str) -> None:
        """Evaluator setup only; navigator code is never given this world object."""
        if station not in {"pickup", "bay_a", "bay_b", "bay_c"}:
            raise ValueError(f"unknown station {station}")
        target = self.data.site(f"dock_{station}").xpos.copy()
        previous = self.data.body("amr").xpos.copy()
        base = self.model.body_pos[self.model.body("amr").id]
        self.data.joint("amr_x").qpos[0] = target[0] - base[0] + 0.01
        self.data.joint("amr_y").qpos[0] = target[1] - base[1]
        self.data.joint("amr_yaw").qpos[0] = 0
        if self._secured:
            shift = np.array([target[0] + 0.01 - previous[0],
                              target[1] - previous[1], 0])
            self.data.joint("parcel_free").qpos[:3] += shift
        self.data.qvel[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self._last_wheels = np.array([
            self.data.joint("amr_left_joint").qpos[0],
            self.data.joint("amr_right_joint").qpos[0],
        ])

    def _sample_safety(self, parcel_active: bool) -> None:
        """Count prohibited contacts for one substep."""
        if self.data.ncon:
            pairs = self.data.contact.geom[:self.data.ncon]
            mover = self._amr_mask
            if parcel_active:
                mover = mover.copy()
                mover[self._parcel_geom] = True
            hits = ((mover[pairs[:, 0]] & self._forbidden_mask[pairs[:, 1]]) |
                    (mover[pairs[:, 1]] & self._forbidden_mask[pairs[:, 0]]))
            self.prohibited_contact_count += int(np.count_nonzero(hits))

    def _sample_clearance(self) -> None:
        """Exact surface distance (negative = penetration) from AMR collision
        geoms to scored obstacles. Sampled at the 100 Hz control rate: the AMR
        moves at most ~4 mm between samples. A cheap centre-to-box proxy only
        preselects which obstacles to measure."""
        amr_xy = self.data.body("amr").xpos[:2]
        centers = self.data.geom_xpos[self._clearance_ids, :2]
        outside = np.maximum(np.abs(amr_xy - centers) -
                             self.model.geom_size[self._clearance_ids, :2], 0)
        proxy = np.linalg.norm(outside, axis=1)
        nearby = self._clearance_ids[proxy <= proxy.min() + CLEARANCE_PREFILTER_M]
        for obstacle in nearby:
            for part in self._amr_collision_ids:
                distance = mujoco.mj_geomDistance(
                    self.model, self.data, int(part), int(obstacle),
                    CLEARANCE_MAX_M, self._fromto)
                if distance < self.min_true_clearance:
                    self.min_true_clearance = float(distance)

    def step(self, *, left: float, right: float, station_action: int,
             seconds: float) -> None:
        steps = round(seconds / STEP_S)
        if (seconds <= 0 or not np.isfinite([left, right, seconds]).all() or
                not math.isclose(steps * STEP_S, seconds, abs_tol=1e-9)):
            raise ValueError("finite commands and timestep-aligned duration required")
        if station_action == START_PICKUP and self._at_dock("pickup") and not self._secured:
            self._pickup_started = float(self.data.time)
            self._arm_start = self._arm_joints()
            parcel = self.data.body("parcel").xpos.copy()
            deck = self.data.site("deck_center").xpos.copy()
            self._arm_pick = self._arm_ik(parcel + np.array([0, 0, 0.13]))
            self._arm_deck = self._arm_ik(deck + np.array([0, 0, 0.13]))
        elif station_action == SECURE_DECK:
            deck = self.data.site("deck_center").xpos
            parcel = self.data.body("parcel").xpos
            if self._grasped and np.linalg.norm(parcel - deck) < 0.28:
                self.data.eq_active[self.model.equality("arm_grasp").id] = False
                self._activate_weld("deck_clamp", "amr")
                self._secured = True
                self._secured_at = float(self.data.time)
                self._pickup_started = None
        elif station_action == START_UNLOAD and self._secured:
            bay = next((name for name in ("bay_a", "bay_b", "bay_c")
                        if self._at_dock(name)), None)
            if bay is not None:
                self._activate_weld("dock_latch", "amr", "world")
                self.data.eq_active[self.model.equality("deck_clamp").id] = False
                self._activate_weld("shuttle_clamp", "unload_shuttle")
                self._unload_started = float(self.data.time)
                self._unload_station = bay
                self._unload_released = False
        elif station_action == INJECT_BLOCKAGE:
            if self._scenario not in {"blocked", "unreachable", "generated"}:
                raise ValueError("blockage action requires a blockage scenario")
            self.model.geom_contype[self._blocker_geom] = 1
            self.model.geom_conaffinity[self._blocker_geom] = 1
            self._blockage_injected = True
        elif station_action not in (0, START_PICKUP, SECURE_DECK,
                                    START_UNLOAD, INJECT_BLOCKAGE):
            raise NotImplementedError("other station actions begin in later tickets")
        self.data.ctrl[:2] = (left, right)
        remaining = steps
        while remaining:
            self._arm_control()
            self._shuttle_control()
            if self._scenario == "traffic":
                # Scenario truth: the crossing starts when the AMR physically
                # approaches the aisle, so route changes cannot desynchronize it.
                if (self._traffic_started_at is None and
                        self.data.body("amr").xpos[0] > TRAFFIC_TRIGGER_X):
                    self._traffic_started_at = float(self.data.time)
                start = self._traffic_started_at
                self.data.actuator("traffic_motor").ctrl[0] = (
                    0.0 if start is None else
                    3.0 * self._ease((self.data.time - start) / 8.0))
            elif self._scenario == "blocked":
                self.data.actuator("traffic_motor").ctrl[0] = (
                    3.0 * self._ease((self.data.time - 34.0) / 8.0))
            self.data.actuator("blocker_motor").ctrl[0] = (
                1.85 if self._blockage_injected else 0.0)
            # Controllers update at 100 Hz, but safety evidence (contacts and
            # clearance) is sampled after every STEP_S substep so that brief
            # contacts between control updates are never lost.
            chunk = min(5, remaining)
            parcel_active = self._secured and self._unload_started is None
            for _ in range(chunk):
                mujoco.mj_step(self.model, self.data)
                self._sample_safety(parcel_active)
            self._sample_clearance()
            remaining -= chunk
            if (self._scenario == "lost_load" and self._secured and
                    self._secured_at is not None and
                    self.data.time - self._secured_at >= 0.5 and
                    abs(left) + abs(right) > 0.1):
                # This scenario represents a clamp whose retention fails under
                # motion.  The load switch must drop because the physical weld
                # is removed, not because the mission fabricates a fault bit.
                self.data.eq_active[self.model.equality("deck_clamp").id] = False
                self._secured = False
        if not np.isfinite(self.data.qpos).all():
            raise RuntimeError("industrial world state became nonfinite")

    def observe(self) -> IndustrialSensorFrame:
        angles = np.linspace(-math.pi, math.pi, LIDAR_RAYS, endpoint=False)
        yaw = float(self.data.joint("amr_yaw").qpos[0])
        bearings = angles + yaw
        vectors = np.column_stack((np.cos(bearings), np.sin(bearings),
                                   np.zeros(LIDAR_RAYS))).astype(np.float64).ravel()
        distances = np.empty(LIDAR_RAYS, dtype=np.float64)
        geom_ids = np.empty(LIDAR_RAYS, dtype=np.int32)
        center = self.data.body("amr").xpos
        origin = np.array([center[0], center[1], self._lidar_height], dtype=np.float64)
        visible_groups = np.array([1, 1, 1, 1, 1, 0], dtype=np.uint8)
        mujoco.mj_multiRay(self.model, self.data, origin, vectors, visible_groups, True,
                           self.model.body("amr").id, geom_ids, distances, None,
                           LIDAR_RAYS, LIDAR_MAX_M)
        distances = np.where(distances < 0, LIDAR_MAX_M, distances)
        distances = np.clip(distances + self._sensor_rng.normal(0, 0.005, LIDAR_RAYS),
                            0, LIDAR_MAX_M)
        if self._scenario == "dropout" and 35.0 <= self.data.time <= 40.0:
            distances[:] = LIDAR_MAX_M
        wheels = np.array([
            self.data.joint("amr_left_joint").qpos[0],
            self.data.joint("amr_right_joint").qpos[0],
        ])
        wheel_delta = (wheels - self._last_wheels) * 1.02
        if self.data.time > 0:
            wheel_delta += self._sensor_rng.normal(0, 0.0002, size=2)
        station_ids = []
        station_ranges = []
        station_bearings = []
        dock_contact = False
        for station in ("depot", "pickup", "bay_a", "bay_b", "bay_c"):
            displacement = self.data.site(f"dock_{station}").xpos[:2] - center[:2]
            distance = float(np.linalg.norm(displacement))
            if distance < 1.0:
                station_ids.append(station)
                station_ranges.append(max(0.0, distance + self._sensor_rng.normal(0, 0.01)))
                relative_bearing = math.atan2(displacement[1], displacement[0]) - yaw
                station_bearings.append(
                    (relative_bearing + self._sensor_rng.normal(0, 0.01) + math.pi)
                    % (2 * math.pi) - math.pi)
                dock_contact |= distance < 0.15
        for array in (wheel_delta, angles, distances):
            array.setflags(write=False)
        ranges = np.asarray(station_ranges, dtype=float)
        ranges.setflags(write=False)
        directions = np.asarray(station_bearings, dtype=float)
        directions.setflags(write=False)
        gyro = float(self.data.joint("amr_yaw").qvel[0])
        if self.data.time > 0:
            gyro += float(self._sensor_rng.normal(0, 0.002))
        on_deck = np.linalg.norm(
            self.data.body("parcel").xpos - self.data.site("deck_center").xpos) < 0.28
        held_by_shuttle = bool(self.data.eq_active[
            self.model.equality("shuttle_clamp").id])
        load_mass = 1.2 if self._secured and (on_deck or held_by_shuttle) else 0.0
        frame = IndustrialSensorFrame(float(self.data.time), wheel_delta, gyro,
                                      angles, distances, tuple(station_ids), ranges,
                                      directions,
                                      dock_contact, load_mass)
        self._last_wheels = wheels
        return frame

    def render_rgb(self, *, width: int = 1280, height: int = 720,
                   camera: str = "overview") -> np.ndarray:
        with mujoco.Renderer(self.model, height=height, width=width) as renderer:
            renderer.update_scene(self.data, camera=camera)
            return renderer.render().copy()

    def truth_grid(self, *, origin: np.ndarray, resolution: float,
                   shape: tuple[int, int]) -> np.ndarray:
        """Evaluator-only rasterization of physical static solids, never a sensor."""
        rows, cols = np.indices(shape)
        x = origin[0] + (cols + 0.5) * resolution
        y = origin[1] + (rows + 0.5) * resolution
        occupied = np.zeros(shape, dtype=bool)
        for geom_id in range(self.model.ngeom):
            name = self.model.geom(geom_id).name or ""
            if not name.startswith(("rack_", "pallet_", "wall_", "conveyor_")):
                continue
            if name.endswith(("_goods", "_belt")):
                continue
            center = self.data.geom_xpos[geom_id, :2]
            size = self.model.geom_size[geom_id, :2] + resolution * 0.5
            occupied |= (np.abs(x - center[0]) <= size[0]) & (np.abs(y - center[1]) <= size[1])
        return occupied.astype(np.int8)
