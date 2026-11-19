"""Replay check (ticket 27): re-run a recorded command log in lockstep and compare with the original.

The run record written by recorder.py holds every velocity command that reached the simulator (type "command": sim time,
linear x, angular z). Replaying them into a paused simulator that is stepped by hand removes the clock jitter of the live run,
so a difference to the original shows what the live run added (Nav2 timing, sensor load) and not a harness fault.
"""
import json, math, statistics
from pathlib import Path


class ReplayError(Exception):
    """The replay could not be set up or run (a crash of the check, as opposed to a mismatch, which is only a warning)."""


def command_schedule(record_path):
    """[(sim_t, linear_x, angular_z)] in the order the commands reached the simulator."""
    out = []
    for line in Path(record_path).read_text().splitlines():
        if '"command"' not in line[:30]:
            continue
        r = json.loads(line)
        if r.get("type") != "command":
            continue
        if out and r["t"] < out[-1][0]:
            raise ReplayError(f"command log goes backwards in time at t={r['t']} (after {out[-1][0]})")
        out.append((r["t"], r["linear"], r["angular"]))
    if not out:
        raise ReplayError(f"no commands in {record_path}")
    return out


def _advance(world, target_t, dt, chunk):
    """Step the world until its clock reads target_t, at most `chunk` physics steps per request."""
    todo = round((target_t - world.now()) / dt)
    if todo < 0:
        raise ReplayError(f"target time {target_t} is in the past (the clock reads {world.now():.6f})")
    while todo > 0:
        n = min(chunk, todo)
        world.step(n)
        todo -= n


def replay_lockstep(schedule, world, dt=0.004, chunk=10, end_t=None):
    """Drive a paused world by hand: step to each command's sim time, publish it, pause briefly for the reply to settle.

    `world` is the simulator boundary: now() sim time, step(n) advance n physics steps and return when the clock has moved,
    publish(linear, angular), settle(). The 10 ms settle pause after each command is the P1 finding that removed lost step replies.
    """
    for t, linear, angular in schedule:
        _advance(world, t, dt, chunk)
        world.publish(linear, angular)
        world.settle()
    if end_t is not None:
        _advance(world, end_t, dt, chunk)


WARN_DIFF_M = 0.05      # written before any real replay: a trajectory difference above 5 cm is reported as a warning
                        # (P1: live runs on their own clock differed by up to 3 cm along the path; lockstep runs by 0)


def _bot_track(record_path, name):
    """{sim_t rounded to microseconds: (x, y)} of the robot, from the pose rows of a run record."""
    track = {}
    for line in Path(record_path).read_text().splitlines():
        if '"pose"' not in line[:30]:
            continue
        r = json.loads(line)
        if r.get("type") == "pose" and name in r["poses"]:
            p = r["poses"][name]
            track[round(r["t"], 6)] = (p[0], p[1])
    return track


def compare(original_record, replay_record, spec):
    """Verdict and trajectory of the replay against the original run. A difference is a warning, never an exception.

    Raises ReplayError only when the replay record cannot be compared at all (no robot poses in it).
    """
    from patrol_eval import evaluate
    name = spec["robot"]["name"]
    orig, rep = _bot_track(original_record, name), _bot_track(replay_record, name)
    if not rep:
        raise ReplayError(f"no poses of {name} in the replay record {replay_record}")
    if not orig:
        raise ReplayError(f"no poses of {name} in the original record {original_record}")
    common = sorted(set(orig) & set(rep))
    diffs = [math.dist(orig[t], rep[t]) for t in common]
    traj = {"rows_original": len(orig), "rows_replay": len(rep), "rows_compared": len(common),
            "coverage": len(common) / len(orig),
            "max_diff_m": max(diffs) if diffs else None,
            "median_diff_m": statistics.median(diffs) if diffs else None,
            "final_diff_m": diffs[-1] if diffs else None}
    vo, vr = evaluate(spec, original_record), evaluate(spec, replay_record)
    keys = ("pass", "visited_order", "dock_reached", "collisions")
    match = all(vo[k] == vr[k] for k in keys)
    warnings = []
    if not match:
        warnings.append("verdict differs: " + ", ".join(f"{k} {vo[k]!r} -> {vr[k]!r}" for k in keys if vo[k] != vr[k]))
    if traj["max_diff_m"] is None or traj["max_diff_m"] > WARN_DIFF_M:
        size = "no common sim times" if traj["max_diff_m"] is None else f"max {traj['max_diff_m']:.3f} m, median {traj['median_diff_m']:.3f} m, final {traj['final_diff_m']:.3f} m"
        warnings.append(f"trajectory differs from the original: {size} (limit {WARN_DIFF_M} m)")
    if traj["coverage"] < 0.99:
        warnings.append(f"the replay covers {traj['coverage']:.1%} of the original's sim times")
    mt_o, mt_r = vo.get("mission_time"), vr.get("mission_time")
    return {"verdict_match": match, "verdict_original": {k: vo[k] for k in keys}, "verdict_replay": {k: vr[k] for k in keys},
            "mission_time_diff_s": None if mt_o is None or mt_r is None else mt_r - mt_o,
            "trajectory": traj, "warnings": warnings}


def perturb_linear(schedule, factor):
    """The same commands with the linear speed scaled: a deliberate change the check must be able to see."""
    return [(t, round(v * factor, 6), w) for t, v, w in schedule]


def summarise_replays(results, perturbed, plain_for_perturbed):
    """Held = every replay matched the original (verdict and trajectory, no warning). Blind = the deliberately perturbed replay
    is not clearly further from the original than the plain replay of the same run (then a mismatch could never show up)."""
    diffs = [r["trajectory"]["max_diff_m"] for r in results]
    plain = plain_for_perturbed["trajectory"]["max_diff_m"]
    seen = perturbed["trajectory"]["max_diff_m"]
    blind = seen is None or plain is None or seen <= max(WARN_DIFF_M, 2 * plain)
    return {"replays": len(results), "held": all(r["verdict_match"] and not r["warnings"] for r in results),
            "warnings": sum(len(r["warnings"]) for r in results), "max_diff_m": max(diffs),
            "perturbed_max_diff_m": seen, "blind": blind}
