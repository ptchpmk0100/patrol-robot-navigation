"""Record one bake-off drive: the ticket 19 mapping drive (Nav2 visits a stop in every room of a generated world) with the 3D cloud and the IMU
logged for replay, and the simulator's ground truth recorded as always. Needs a sourced ROS 2 workspace (tools/run_bakeoff_check.sh does that).

Folder: world files, mapping_mission.json, run_record.jsonl (ground truth), sensors/ (points.bin, imu.bin, meta.json), stack_log.json, launch.log.
"""
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from patrol_worlds import generated as g
from patrol_worlds.route import room_stops


def record_seed(seed, folder, cap_s=700.0):
    """Run the drive for `seed` into `folder` (must not exist). Returns a dict with the outcome; raises nothing for a failed drive."""
    folder = Path(folder)
    tmp = folder.parent / f"{folder.name}.tmp"
    d = g.write_world(g.generate(seed), tmp)
    spec = json.loads((d / "mission.json").read_text())
    sx, sy = spec["start_pose"][:2]
    stops = room_stops(g.generate(seed))
    cps = [{"id": f"room{i + 1}", "position": [round(x - sx, 3), round(y - sy, 3)], "radius": 0.5, "inspect_s": 0.0, "optional": False}
           for i, (x, y) in enumerate(stops[:-1])]
    (d / "mapping_mission.json").write_text(json.dumps({"schema": 1, "world": spec["world"], "seed": seed, "start_pose": [0.0, 0.0, 0.0],
                                                        "checkpoints": cps, "dock": {"position": [0.0, 0.0], "radius": 0.5},
                                                        "time_limit_s": 1500.0}, indent=1) + "\n")
    ymap = (d / "map.yaml").read_text()
    (d / "true_map_start_frame.yaml").write_text("".join(
        f"origin: [{round(float(l.split('[')[1].split(',')[0]) - sx, 3)}, {round(float(l.split(',')[1]) - sy, 3)}, 0.0]\n" if l.startswith("origin") else l + "\n"
        for l in ymap.splitlines()))
    env = dict(os.environ, GZ_PARTITION=f"bakeoff-{os.getpid()}-{seed}", ROS_DOMAIN_ID=str(100 + (os.getpid() + seed) % 100))
    log = open(d / "launch.log", "w")
    launch = subprocess.Popen(["ros2", "launch", "patrol_sim", "patrol_world.launch.py", f"world_dir:={d}", f"run_dir:={d}", "mode:=slam",
                               f"mission:={d / 'mapping_mission.json'}", f"map_yaml:={d / 'true_map_start_frame.yaml'}", f"seed:={seed}",
                               f"sensor_log:={d / 'sensors'}"], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    t0 = time.time()
    while launch.poll() is None and time.time() - t0 < cap_s:
        time.sleep(1.0)
    capped = launch.poll() is None
    if capped:
        for sig, wait in ((signal.SIGINT, 40), (signal.SIGKILL, 10)):
            try:
                os.killpg(launch.pid, sig)
                launch.wait(timeout=wait)
                break
            except (subprocess.TimeoutExpired, ProcessLookupError):
                continue
    try:
        os.killpg(launch.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    sl = d / "stack_log.json"
    stack_log = json.loads(sl.read_text()) if sl.exists() else {}
    ok = (not capped and stack_log.get("result") == "TaskResult.SUCCEEDED" and stack_log.get("missed_waypoints") == []
          and (d / "sensors" / "meta.json").exists())
    out = {"seed": seed, "wall_s": round(time.time() - t0, 1), "capped": capped, "mission_result": stack_log.get("result"),
           "missed_waypoints": stack_log.get("missed_waypoints"), "ok": ok}
    d.rename(folder)
    tmp.rmdir()
    return out
