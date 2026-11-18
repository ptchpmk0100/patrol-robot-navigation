"""Verified safe stop (ticket 22): did a faulted run end with the robot standing still, without a collision, before the time limit?

A fault case is acceptable when the mission completed (verdict pass) or when the run ended in a verified safe stop. Judged from the run
record and the verdict only, never from what the stack says.
safe stop = all of:
  - the run started (not a failed start: a robot that never moved did not stop safely, it never ran),
  - 0 collisions in the whole run,
  - the record is complete (not truncated, not aborted) and ends before the mission time limit (the stack ended the mission itself),
  - the robot moved less than `still_m` (0.05 m) over the last `tail_s` (1 s) of the record (it is standing still at the end; the record ends
    about a second after the stack ends the mission, so a longer tail would reach back into the braking),
  - the robot is not inside a collision at the end (no contact in the last tail).
"""
import json, math
from pathlib import Path

from .metrics import _poses

TAIL_S = 1.0
STILL_M = 0.05


def safe_stop(spec, record_path, verdict, tail_s=TAIL_S, still_m=STILL_M):
    why = []
    if verdict["failed_start"]:
        why.append("failed start: the robot never ran, so nothing was stopped")
    if verdict["collisions"]:
        why.append(f"{verdict['collisions']} collision(s)")
    if verdict["truncated"] or verdict["aborted"]:
        why.append("record truncated or aborted (the stack did not end the mission itself)")
    pts = _poses(record_path, spec["robot"]["name"])
    if len(pts) < 2:
        return {"safe_stop": False, "reasons": why + ["no pose rows"], "final_move_m": None}
    t_end = pts[-1][0]
    if t_end - pts[0][0] >= spec["time_limit_s"]:
        why.append("the run reached the time limit (no clean end)")
    tail = [p for p in pts if p[0] >= t_end - tail_s]
    move = max(math.dist(tail[0][1:], p[1:]) for p in tail)
    if t_end - pts[0][0] < tail_s:
        why.append("the run is shorter than the observation tail")
    if move >= still_m:
        why.append(f"the robot was still moving at the end ({move:.2f} m in the last {tail_s:.0f} s)")
    return {"safe_stop": not why, "reasons": why, "final_move_m": move}
