"""Independent evaluator: scores one run from the mission spec and the ground-truth run record only.

It reads files and imports nothing from the navigation stack, ROS or the simulator.
"""
from .core import evaluate, register_world

__all__ = ["evaluate", "register_world"]
