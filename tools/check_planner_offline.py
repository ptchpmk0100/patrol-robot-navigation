#!/usr/bin/env python3
"""check-planner-offline (ticket 47, seam 1): does the global planner plan for the real body (1.0 x 0.78 m), with no simulator?

Starts only map_server + planner_server (the global costmap from the same nav2 config file the stack uses, static layer and inflation
only) on the true map of a generated world, in the robot's start frame (the frame check-mapping drives in). It asks the planner for the plans
that failed in check-mapping seed 3 (start and goal read from outputs/mapping/20261119-105823/rep*/gen_s3/launch.log, rooms 6 to 8) plus
every leg of the scripted room visit, then checks every pose of each returned path with the evaluator's oriented rectangle
(patrol_eval.core._rect / _overlap / _gap, half length 0.5, half width 0.39) against the true obstacle rectangles.
A plan fails if the planner refuses it, returns no poses, or any pose of the path overlaps an obstacle.
Start and goal headings point along the straight line start -> goal (the logs record positions only).
Catches: a refused plan, a path that clips the body. Misses: how the controller follows the path, moving things, the scan layer.

--drift-from <mapping folder> (ticket 47 seam 2): replays the failed plans of that check-mapping folder (this seed) with the obstacle layer ON. For
each case the scan is ray-cast from the robot's TRUE pose (run_record.jsonl, same wall time) while the transform map -> base_link and the plan
start use the pose the stack BELIEVED (the position printed in launch.log); a control row per case uses the true pose for both. The believed
heading is taken equal to the true heading (the logs print positions only), so a rotation of the map -> odom correction is not reproduced.
Catches: whether a scan seen from a wrong place makes the global costmap refuse a plan. Misses: what slam_toolbox did to cause the offset.
Exit 0 only if every plan passes. Output: outputs/planner_offline/<time>/ (world files, params_override.yaml, node logs, result.json).
"""
import argparse, json, math, os, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_eval.core import _gap, _overlap, _rect  # noqa: E402
from patrol_worlds import generated as g  # noqa: E402
from patrol_worlds.route import room_stops  # noqa: E402

DEFAULT_PARAMS = ROOT / "ros2_ws/src/patrol_sim/config/nav2_patrol.yaml"
# (start, goal) in the start frame, taken from "GridBased plugin failed to plan from (..) to (..)" lines of
# outputs/mapping/20261119-105823/rep*/gen_s3/launch.log (seed 3, rooms 6 to 8): the 7 pairs that failed at least 4 times
SEED3_FAILED = [((7.21, 0.00), (7.65, -4.25)), ((6.70, 0.14), (2.15, -4.35)), ((7.04, 0.30), (2.15, -4.35)), ((7.04, 0.30), (7.65, -4.25)),
                ((6.84, -0.10), (7.65, -4.25)), ((4.90, 0.28), (2.15, -4.35)), ((4.87, -0.09), (2.15, -4.35))]

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--params", default=str(DEFAULT_PARAMS), help="the nav2 config file under test (planner plugin and costmap are read from it)")
ap.add_argument("--plan-timeout-s", type=float, default=15.0)
ap.add_argument("--startup-timeout-s", type=float, default=40.0)
ap.add_argument("--drift-from", help="a check-mapping output folder: replay its failed plans with the scan seen from the true pose (see docstring)")
ap.add_argument("--drift-cases", type=int, default=6, help="at most this many distinct failed plans")
ap.add_argument("--settle-s", type=float, default=4.0, help="drift mode: seconds of scans before each plan")
args = ap.parse_args()

import rclpy  # noqa: E402  (needs the ROS environment sourced, see tools/run_planner_offline_check.sh)
from geometry_msgs.msg import PoseStamped  # noqa: E402
from nav2_msgs.action import ComputePathToPose  # noqa: E402
from rclpy.action import ActionClient  # noqa: E402
import numpy as np  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from nav2_msgs.srv import ClearEntireCostmap  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402
from tf2_ros import TransformBroadcaster  # noqa: E402

out = ROOT / "outputs" / "planner_offline" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True, exist_ok=False)
world = g.generate(args.seed)
d = g.write_world(world, out)
spec = json.loads((d / "mission.json").read_text())
sx, sy = spec["start_pose"][:2]
hl, hw = spec["robot"]["half_length"], spec["robot"]["half_width"]
# the true map expressed in the robot's start frame, exactly as check_mapping.py writes it
(d / "true_map_start_frame.yaml").write_text("".join(
    f"origin: [{round(float(l.split('[')[1].split(',')[0]) - sx, 3)}, {round(float(l.split(',')[1]) - sy, 3)}, 0.0]\n" if l.startswith("origin") else l + "\n"
    for l in (d / "map.yaml").read_text().splitlines()))
obstacles = [(o["name"], _rect(o["pose"][0] - sx, o["pose"][1] - sy, o["pose"][2], o["size"][0] / 2, o["size"][1] / 2)) for o in spec["obstacles"]]

def drift_cases(folder, seed, limit):
    """Distinct failed plans of a check-mapping folder: believed start, goal, true pose (x, y, yaw) in the start frame at the same wall time."""
    sys.path.insert(0, str(ROOT / "tools"))
    import re
    import check_localization_drift as dr
    rx = re.compile(r"\[(\d+\.\d+)\] \[planner_server\]: .*failed to plan from \(([-\d.]+), ([-\d.]+)\) to \(([-\d.]+), ([-\d.]+)\)")
    cases, seen = [], set()
    for run in sorted(Path(folder).glob(f"rep*/gen_s{seed}")):
        rsx, rsy = json.loads((run / "mission.json").read_text())["start_pose"][:2]
        rows = dr.true_poses(run / "run_record.jsonl")
        for line in (run / "launch.log").read_text(errors="replace").splitlines():
            m = rx.search(line)
            if not m:
                continue
            t, bx, by, gx, gy = float(m.group(1)), *(float(m.group(i)) for i in (2, 3, 4, 5))
            _, tx, ty, tyaw = dr.nearest(rows, t)
            key = (round(bx * 2), round(by * 2), round(gx * 2), round(gy * 2), run.parent.name)
            if key in seen:
                continue
            seen.add(key)
            cases.append((f"{run.parent.name}@{t - rows[0][0]:.0f}s", (bx, by), (gx, gy), (tx - rsx, ty - rsy, tyaw)))
    step = max(1, len(cases) // limit)
    return cases[::step][:limit]


def raycast(true_pose, obs, n=360, rmax=25.0):
    """Ranges of a 360 degree scan from true_pose (x, y, yaw) against oriented rectangles (cx, cy, yaw, hx, hy); inf when nothing is hit."""
    ox, oy, oyaw = true_pose
    ang = oyaw + (-math.pi + np.arange(n) * (2 * math.pi / n))
    dx, dy = np.cos(ang), np.sin(ang)
    best = np.full(n, np.inf)
    for cx, cy, cyaw, hx, hy in obs:
        c, s_ = math.cos(-cyaw), math.sin(-cyaw)
        px, py = c * (ox - cx) - s_ * (oy - cy), s_ * (ox - cx) + c * (oy - cy)
        qx, qy = c * dx - s_ * dy, s_ * dx + c * dy
        tmin, tmax = np.full(n, -np.inf), np.full(n, np.inf)
        for p0, q, h in ((px, qx, hx), (py, qy, hy)):
            with np.errstate(divide="ignore", invalid="ignore"):
                t1, t2 = (-h - p0) / q, (h - p0) / q
            lo, hi = np.minimum(t1, t2), np.maximum(t1, t2)
            par = np.abs(q) < 1e-12
            lo = np.where(par, np.where(abs(p0) <= h, -np.inf, np.inf), lo)
            hi = np.where(par, np.where(abs(p0) <= h, np.inf, -np.inf), hi)
            tmin, tmax = np.maximum(tmin, lo), np.minimum(tmax, hi)
        hit = (tmax >= np.maximum(tmin, 0.0)) & (tmin <= rmax)
        t_hit = np.where(tmin > 0.0, tmin, tmax)
        best = np.where(hit & (t_hit > 0.0), np.minimum(best, t_hit), best)
    return best


stops = [(round(x - sx, 3), round(y - sy, 3)) for x, y in room_stops(world)]
legs = list(zip([(0.0, 0.0)] + stops[:-1], stops))        # the scripted visit: start -> room 1 -> ... -> last stop
plans = ([("seed3-failed", s, e) for s, e in SEED3_FAILED] if args.seed == 3 else []) + [(f"leg{i + 1}", s, e) for i, (s, e) in enumerate(legs)]
if args.drift_from:
    # plan entries become (name, believed start, goal, true pose or None): a drifted row and a control row per failed plan
    plans = []
    for cname, believed, goal_xy, truth in drift_cases(args.drift_from, args.seed, args.drift_cases):
        plans.append((f"{cname}-drifted", believed, goal_xy, truth))
        plans.append((f"{cname}-control", truth[:2], goal_xy, truth))
else:
    plans = [(n, s_, e_, None) for n, s_, e_ in plans]

override = out / "params_override.yaml"
override.write_text(
    "/**:\n  ros__parameters:\n    use_sim_time: false\n"
    + ("" if args.drift_from else "global_costmap:\n  global_costmap:\n    ros__parameters:\n      plugins: [\"static_layer\", \"inflation_layer\"]\n") +
    "lifecycle_manager_offline:\n  ros__parameters:\n    autostart: true\n    bond_timeout: 8.0\n    node_names: [\"map_server\", \"planner_server\"]\n")
os.environ["ROS_DOMAIN_ID"] = str(100 + (os.getpid() + args.seed) % 100)     # the client and the nodes share one private domain
env = dict(os.environ)
pf = ["--ros-args", "--params-file", args.params, "--params-file", str(override)]
log = open(out / "nodes.log", "w")
procs = [subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True) for cmd in (
    ["ros2", "run", "nav2_map_server", "map_server", *pf, "-p", f"yaml_filename:={d / 'true_map_start_frame.yaml'}"],
    ["ros2", "run", "nav2_planner", "planner_server", *pf],
    *([] if args.drift_from else [["ros2", "run", "tf2_ros", "static_transform_publisher", "--frame-id", "map", "--child-frame-id", "base_link"]]),
    ["ros2", "run", "nav2_lifecycle_manager", "lifecycle_manager", "--ros-args", "-r", "__node:=lifecycle_manager_offline",
     "--params-file", args.params, "--params-file", str(override)])]


def stop_all():
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    time.sleep(3.0)
    for p in procs:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def pose(x, y, yaw, node):
    m = PoseStamped()
    m.header.frame_id = "map"
    m.header.stamp = node.get_clock().now().to_msg()
    m.pose.position.x, m.pose.position.y = float(x), float(y)
    m.pose.orientation.z, m.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
    return m


def check_path(path):
    """Smallest gap between the body rectangle and any obstacle over every pose of the path, and the first clipping pose (or None)."""
    pts = [(p.pose.position.x, p.pose.position.y) for p in path.poses]
    best, first_clip = math.inf, None
    for i, (x, y) in enumerate(pts):
        j = min(i + 1, len(pts) - 1)
        k = max(j - 1, 0) if j == i else i
        yaw = math.atan2(pts[j][1] - pts[k][1], pts[j][0] - pts[k][0]) if pts[j] != pts[k] else 0.0
        body = _rect(x, y, yaw, hl, hw)
        for name, ob in obstacles:
            gap = 0.0 if _overlap(body, ob) else _gap(body, ob)
            if gap < best:
                best = gap
            if gap == 0.0 and first_clip is None:
                first_clip = {"pose_index": i, "xy": [round(x, 3), round(y, 3)], "yaw": round(yaw, 3), "obstacle": name}
    return best, first_clip


results, fails = [], []
try:
    rclpy.init()
    node = rclpy.create_node("planner_offline_check")
    client = ActionClient(node, ComputePathToPose, "compute_path_to_pose")
    t0 = time.time()
    while not client.wait_for_server(timeout_sec=1.0):
        if time.time() - t0 > args.startup_timeout_s or any(p.poll() is not None and p.args[2] in ("map_server", "planner_server") for p in procs):
            print(f"FAIL: planner server did not come up in {args.startup_timeout_s:.0f} s (see {out / 'nodes.log'})", flush=True)
            sys.exit(1)
    state = {"believed": (0.0, 0.0, 0.0), "true": None}
    if args.drift_from:
        tfb, scan_pub = TransformBroadcaster(node), node.create_publisher(LaserScan, "/scan", 10)
        clear = node.create_client(ClearEntireCostmap, "/global_costmap/clear_entirely_global_costmap")
        obs_true = [(o["pose"][0] - sx, o["pose"][1] - sy, o["pose"][2], o["size"][0] / 2, o["size"][1] / 2) for o in spec["obstacles"]]

        def tick():
            bx, by, byaw = state["believed"]
            stamp = node.get_clock().now().to_msg()
            tf = TransformStamped()
            tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, "map", "base_link"
            tf.transform.translation.x, tf.transform.translation.y = bx, by
            tf.transform.rotation.z, tf.transform.rotation.w = math.sin(byaw / 2), math.cos(byaw / 2)
            tfb.sendTransform(tf)
            if state["true"]:
                sc = LaserScan()
                sc.header.stamp, sc.header.frame_id = stamp, "base_link"
                sc.angle_min, sc.angle_max, sc.angle_increment = -math.pi, math.pi, 2 * math.pi / 360
                sc.range_min, sc.range_max, sc.scan_time = 0.25, 25.0, 0.1
                sc.ranges = [float(r) if math.isfinite(r) else float("inf") for r in raycast(state["true"], obs_true)]
                scan_pub.publish(sc)
        node.create_timer(0.1, tick)

    def spin_for(sec):
        end = time.time() + sec
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.05)

    for name, s, e, truth in plans:
        if args.drift_from:      # a clean global costmap for every case, then the scans of this case
            state["believed"], state["true"] = (*s, truth[2]), truth
            if clear.wait_for_service(timeout_sec=5.0):
                cf = clear.call_async(ClearEntireCostmap.Request())
                rclpy.spin_until_future_complete(node, cf, timeout_sec=5.0)
            spin_for(args.settle_s)
        yaw = math.atan2(e[1] - s[1], e[0] - s[0])
        goal = ComputePathToPose.Goal()
        goal.start, goal.goal, goal.use_start, goal.planner_id = pose(*s, yaw, node), pose(*e, yaw, node), True, "GridBased"
        fut = client.send_goal_async(goal)
        rclpy.spin_until_future_complete(node, fut, timeout_sec=args.plan_timeout_s)
        row = {"plan": name, "start": list(s), "goal": list(e)}
        if truth:
            row["true_pose"] = [round(v, 3) for v in truth]
            row["offset_m"] = round(math.dist(s, truth[:2]), 2)
        if not fut.done() or not fut.result().accepted:
            row["verdict"] = "refused"
            row["detail"] = "goal not accepted"
        else:
            rfut = fut.result().get_result_async()
            rclpy.spin_until_future_complete(node, rfut, timeout_sec=args.plan_timeout_s)
            res = rfut.result().result if rfut.done() else None
            if res is None or not res.path.poses:
                row["verdict"] = "refused"
                row["detail"] = f"no path (error_code {getattr(res, 'error_code', 'timeout')})"
            else:
                row["planning_time_s"] = round(res.planning_time.sec + res.planning_time.nanosec * 1e-9, 4)
                gap, clip = check_path(res.path)
                row.update(poses=len(res.path.poses), min_gap_m=round(gap, 3), first_clip=clip, verdict="clips" if clip else "ok")
        results.append(row)
        print(f"{name}: ({s[0]:.2f}, {s[1]:.2f}) -> ({e[0]:.2f}, {e[1]:.2f})" + (f" [offset {row['offset_m']} m]" if truth else "") + f": {row['verdict']}"
              + (f" {row.get('detail', '')}" if row["verdict"] == "refused" else f", {row['poses']} poses, min gap {row['min_gap_m']} m"
                 + (f", clip at {row['first_clip']}" if row["first_clip"] else "")), flush=True)
        if row["verdict"] != "ok":
            fails.append(name)
finally:
    stop_all()
(out / "result.json").write_text(json.dumps({"seed": args.seed, "params": args.params, "robot_half": [hl, hw], "plans": results}, indent=1) + "\n")
print(f"check-planner-offline: folder {out}")
if fails:
    print(f"check-planner-offline: {len(fails)} of {len(results)} plans failed: {', '.join(fails)}")
    sys.exit(1)
print(f"check-planner-offline: ok ({len(results)} plans)")
