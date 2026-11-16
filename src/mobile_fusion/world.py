"""A small, headless, physically driven MuJoCo differential rover."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np


TIMESTEP = 0.001
WHEEL_RADIUS = 0.07
TRACK_WIDTH = 0.34
MARKERS = np.array([[-1.5, -1.5], [-1.5, 1.5], [1.5, -1.5], [1.5, 1.5]])

_XML = """
<mujoco model="sensor_fusion_rover">
  <option timestep="0.001" gravity="0 0 -9.81"/>
  <default>
    <joint damping="0.05"/>
    <geom friction="1 0.005 0.0001" condim="3" solref="0.02 1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="3 3 0.1"/>
    <geom name="north_wall" type="box" pos="0 2.05 0.25" size="2.1 0.05 0.25"/>
    <geom name="south_wall" type="box" pos="0 -2.05 0.25" size="2.1 0.05 0.25"/>
    <geom name="east_wall" type="box" pos="2.05 0 0.25" size="0.05 2.1 0.25"/>
    <geom name="west_wall" type="box" pos="-2.05 0 0.25" size="0.05 2.1 0.25"/>
    <body name="base" pos="0 0 0.13">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      <joint name="yaw" type="hinge" axis="0 0 1"/>
      <geom name="chassis" type="box" size="0.18 0.13 0.04" mass="2"
            contype="0" conaffinity="0"/>
      <body name="left" pos="0 0.17 -0.07">
        <joint name="left_wheel" axis="0 1 0"/>
        <geom type="cylinder" size="0.07 0.025" euler="90 0 0" mass="0.2"/>
      </body>
      <body name="right" pos="0 -0.17 -0.07">
        <joint name="right_wheel" axis="0 1 0"/>
        <geom type="cylinder" size="0.07 0.025" euler="90 0 0" mass="0.2"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <velocity name="left_motor" joint="left_wheel" kv="1"/>
    <velocity name="right_motor" joint="right_wheel" kv="1"/>
  </actuator>
</mujoco>
"""


@dataclass(frozen=True)
class Truth:
    time: float
    pose: np.ndarray
    wheel_angles: np.ndarray
    yaw_rate: float


class Rover:
    """The estimator never receives this object; the evaluator owns it."""

    def __init__(self, initial_pose=(-0.7, -0.7, 0.0)) -> None:
        self.model = mujoco.MjModel.from_xml_string(_XML)
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:3] = initial_pose
        mujoco.mj_forward(self.model, self.data)

    def drive(self, *, left: float, right: float, seconds: float) -> None:
        if seconds <= 0 or not np.isfinite((left, right, seconds)).all():
            raise ValueError("wheel command and duration must be finite; duration must be positive")
        steps = round(seconds / TIMESTEP)
        if not np.isclose(steps * TIMESTEP, seconds, atol=1e-9):
            raise ValueError("duration must be an exact multiple of the physics timestep")
        self.data.ctrl[:] = [left, right]
        for _ in range(steps):
            mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all():
            raise RuntimeError("MuJoCo state became non-finite")

    def truth(self) -> Truth:
        return Truth(float(self.data.time), self.data.qpos[:3].copy(),
                     self.data.qpos[3:5].copy(), float(self.data.qvel[2]))
