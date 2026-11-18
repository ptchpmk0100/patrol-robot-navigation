"""Campaign runner (ticket 17): repeat one mission, never lose a run, write a table.

A campaign is a dict: name, mission (path of the mission spec), repeats (>= 1), cap_s (wall-clock cap per run) and
command (argv list; the placeholders {run_dir}, {index} and {seed} are replaced). The command is the stack under test:
it runs one mission and leaves run_record.jsonl in {run_dir}. The campaign judges every run itself with the independent
evaluator; the command's own verdict is never trusted, only its exit code is used as a veto.

Run statuses (all but "passed" count as failed runs, none is ever dropped):
  passed        evaluator pass and the command exited 0
  failed        evaluator fail, or the command exited non-zero
  failed_start  no run record, or the robot never moved (evaluator definition)
  aborted       the wall cap killed the command, or the record says the harness aborted
"""
import json, math, os, signal, statistics, subprocess, time
from pathlib import Path

import numpy as np

from patrol_eval import evaluate, metrics

STATUSES = ("passed", "failed", "failed_start", "aborted")
KILL_GRACE_S = 25.0
P1_REFERENCE = {   # ~/plans/patrol-robot-navigation/p1/REPORT.md, mode B (ROS 2 node + bridge, simulated time, no Nav2, no LiDAR)
    "runs": 9, "mission_time_sd_s": 0.0, "final_pose_max_pair_mm": 0.2,
    "trajectory_vs_run0_median_mm": 8.0, "trajectory_vs_run0_worst_mm": 12.0}


def _stop(proc):
    """SIGINT the process group, then SIGKILL if it is still alive after the grace period."""
    if proc.poll() is None:
        for sig, wait in ((signal.SIGINT, KILL_GRACE_S), (signal.SIGKILL, 10.0)):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                proc.wait(timeout=wait)
                break
            except subprocess.TimeoutExpired:
                continue
    try:
        os.killpg(proc.pid, signal.SIGKILL)            # children that outlived the leader
    except ProcessLookupError:
        pass


def _poses(record_path, name):
    out = []
    for line in Path(record_path).read_text().splitlines():
        if '"type": "pose"' in line[:40] or '"type":"pose"' in line[:40]:
            r = json.loads(line)
            if name in r.get("poses", {}):
                p = r["poses"][name]
                out.append((r["t"], p[0], p[1]))
    return out


def _run_one(spec, mission, index, run_dir):
    cmd = [str(a).format(run_dir=run_dir, index=index, seed=mission["seed"]) for a in spec["command"]]
    env = dict(os.environ, **spec.get("env", {}))
    log = open(run_dir / "campaign_run.log", "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    capped = False
    try:
        proc.wait(timeout=spec["cap_s"])
    except subprocess.TimeoutExpired:
        capped = True
    finally:
        _stop(proc)
        log.close()
    wall = time.time() - t0
    row = {"index": index, "run_dir": str(run_dir), "exit_code": proc.returncode, "capped": capped,
           "wall_s": round(wall, 2), "reasons": []}
    rec = run_dir / "run_record.jsonl"
    verdict = None
    if rec.exists() and rec.stat().st_size > 0:
        try:
            verdict = evaluate(mission, str(rec))
        except Exception as e:                           # noqa: BLE001 - an unreadable record is a failed run, not a crash
            row["reasons"].append(f"evaluator_error:{type(e).__name__}")
    if verdict is not None:
        (run_dir / "campaign_verdict.json").write_text(json.dumps(verdict, indent=1) + "\n")
        row.update({k: verdict.get(k) for k in ("mission_time", "mission_time_moving", "collisions", "path_length",
                                                "min_clearance")})
        row["reasons"] += list(verdict["reasons"])
        try:                                                  # extra metrics need only the record and the spec; never fatal
            row["idle_fraction"] = metrics.idle_fraction(rec, mission, verdict.get("dock_time"))
            row["path_ratio"] = metrics.path_ratio(verdict.get("path_length"), mission)
        except Exception as e:                                # noqa: BLE001
            row["reasons"].append(f"metrics_error:{type(e).__name__}")
    cpu = run_dir / "cpu.json"                                # written by the run command if it measures CPU time (optional)
    if cpu.exists():
        try:
            row["cpu"] = json.loads(cpu.read_text())
        except json.JSONDecodeError:
            row["reasons"].append("cpu_json_unreadable")
    if capped:
        status = "aborted"
        row["reasons"].append("wall_cap")
    elif verdict is None:
        status = "failed_start"
        row["reasons"].append("no_run_record")
    elif verdict["failed_start"]:
        status = "failed_start"
    elif verdict["aborted"]:
        status = "aborted"
    elif not verdict["pass"]:
        status = "failed"
    else:
        status = "passed"
    if status == "passed" and proc.returncode != 0:
        status = "failed"
        row["reasons"].append(f"command_exit_{proc.returncode}")
    row["status"] = status
    if status != "passed":
        for k in ("mission_time", "mission_time_moving"):    # a failed run has no mission time; it stays in the counts
            row[k] = None if status in ("aborted", "failed_start") else row.get(k)
    return row


def _stats(values):
    if not values:
        return None
    return {"n": len(values), "median": statistics.median(values), "worst": max(values), "min": min(values),
            "spread": max(values) - min(values), "sd": statistics.pstdev(values) if len(values) > 1 else 0.0}


def summarise(rows, planned):
    """Counts and time statistics. Refuses a table that has fewer rows than runs planned."""
    if len(rows) != planned:
        raise ValueError(f"{len(rows)} rows for {planned} planned runs")
    counts = {s: sum(r["status"] == s for r in rows) for s in STATUSES}
    ok = [r for r in rows if r["status"] == "passed"]
    return {"planned": planned, **counts, "pass_rate": counts["passed"] / planned if planned else 0.0,
            "scenario_pass": counts["passed"] == planned,
            "mission_time": _stats([r["mission_time"] for r in ok if r.get("mission_time") is not None]),
            "mission_time_moving": _stats([r["mission_time_moving"] for r in ok if r.get("mission_time_moving") is not None]),
            "wall_s": _stats([r["wall_s"] for r in rows]),
            "path_length": _stats([r["path_length"] for r in ok if r.get("path_length") is not None]),
            "min_clearance": _stats([r["min_clearance"] for r in ok if r.get("min_clearance") is not None]),
            "idle_fraction": _stats([r["idle_fraction"] for r in ok if r.get("idle_fraction") is not None]),
            "path_ratio": _stats([r["path_ratio"] for r in ok if r.get("path_ratio") is not None]),
            "collisions_total": sum(r.get("collisions") or 0 for r in rows)}


def _markdown(table):
    s = table["summary"]
    lines = [f"# Campaign {table['name']}", "",
             f"{s['planned']} runs planned: {s['passed']} passed, {s['failed']} failed, {s['failed_start']} failed starts, "
             f"{s['aborted']} aborted (pass rate {s['pass_rate']:.2f}; scenario {'PASS' if s['scenario_pass'] else 'FAIL'}).", "",
             "| run | status | wall s | mission s | moving s | path m | clearance m | collisions | reasons |", "|---|---|---|---|---|---|---|---|---|"]
    f = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"          # noqa: E731
    for r in table["runs"]:
        lines.append(f"| {r['index']} | {r['status']} | {f(r['wall_s'], 1)} | {f(r.get('mission_time'), 1)} | "
                     f"{f(r.get('mission_time_moving'), 1)} | {f(r.get('path_length'))} | {f(r.get('min_clearance'), 3)} | "
                     f"{r.get('collisions', '-')} | {', '.join(r['reasons']) or '-'} |")
    lines += ["", "| metric (passed runs) | n | median | worst | min | spread | sd |", "|---|---|---|---|---|---|---|"]
    for k, label, nd in (("mission_time", "mission time s (from first pose row)", 2),
                         ("mission_time_moving", "mission time s (from first motion)", 2),
                         ("path_length", "path length m", 3), ("min_clearance", "min clearance m", 3), ("wall_s", "wall s", 1)):
        st = s.get(k)
        lines.append(f"| {label} | " + (" | ".join([str(st["n"])] + [f(st[x], nd) for x in ("median", "worst", "min", "spread", "sd")])
                                       if st else "0 | - | - | - | - | -") + " |")
    return "\n".join(lines) + "\n"


def run_campaign(spec, out_dir):
    """Run spec["repeats"] missions one after another, each in out_dir/run-NN. Never overwrites an existing folder."""
    if spec["repeats"] < 1:
        raise ValueError("repeats must be at least 1")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    mission = json.loads(Path(spec["mission"]).read_text())
    rows = []
    for i in range(spec["repeats"]):
        run_dir = out_dir / f"run-{i:02d}"
        run_dir.mkdir()
        rows.append(_run_one(spec, mission, i, run_dir))
        print(f"campaign {spec['name']}: run {i} {rows[-1]['status']} wall {rows[-1]['wall_s']} s "
              f"mission_time {rows[-1].get('mission_time')}", flush=True)
        (out_dir / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))   # a crash keeps the finished rows
    table = {"schema": 1, "name": spec["name"], "mission": str(spec["mission"]), "seed": mission["seed"],
             "cap_s": spec["cap_s"], "command": spec["command"], "runs": rows,
             "summary": summarise(rows, spec["repeats"])}
    (out_dir / "table.json").write_text(json.dumps(table, indent=1) + "\n")
    (out_dir / "table.md").write_text(_markdown(table))
    return table


def audit(table, out_dir):
    """Cross-check the table against the folder on disk. Returns a list of problems (empty = consistent)."""
    out_dir = Path(out_dir)
    problems = []
    runs = table["runs"]
    if [r["index"] for r in runs] != list(range(len(runs))):
        problems.append(f"run indices are {[r['index'] for r in runs]}, expected 0..{len(runs) - 1}")
    planned = table["summary"]["planned"]
    if len(runs) != planned:
        problems.append(f"{len(runs)} rows for {planned} planned runs")
    on_disk = sorted(p.name for p in out_dir.glob("run-*") if p.is_dir())
    in_table = {Path(r["run_dir"]).name for r in runs}
    for name in on_disk:
        if name not in in_table:
            problems.append(f"{name} is on disk but has no row in the table")
    for r in runs:
        name = Path(r["run_dir"]).name
        if name not in on_disk:
            problems.append(f"{name} has a row but no folder")
            continue
        if r["status"] not in STATUSES:
            problems.append(f"{name} has unknown status {r['status']!r}")
        if r["capped"] and r["status"] != "aborted":
            problems.append(f"{name} was capped at the wall limit but is recorded as {r['status']!r}, not aborted")
        rec = out_dir / name / "run_record.jsonl"
        if r["status"] == "passed":                            # a pass must be re-derivable from the record
            if not rec.exists():
                problems.append(f"{name} is recorded as passed but has no run record")
            else:
                v = evaluate(json.loads(Path(table["mission"]).read_text()), str(rec))
                if not v["pass"]:
                    problems.append(f"{name} is recorded as passed but the evaluator says fail: {v['reasons']}")
        elif not rec.exists() and r["status"] not in ("failed_start", "aborted"):
            problems.append(f"{name} has no run record but is recorded as {r['status']!r}")
    s = table["summary"]
    recount = {st: sum(r["status"] == st for r in runs) for st in STATUSES}
    for st, n in recount.items():
        if s.get(st) != n:
            problems.append(f"summary says {s.get(st)} {st} runs, the rows say {n}")
    return problems


def _dist_to_polyline(p, line):
    best = math.inf
    for a, b in zip(line, line[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        u = 0.0 if dx == dy == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy)))
        best = min(best, math.hypot(p[0] - (a[0] + u * dx), p[1] - (a[1] + u * dy)))
    return best


def _dists_to_polyline(points, line, chunk=256):
    """Same numbers as _dist_to_polyline for every point, vectorised: the plain-Python version cost points x segments steps per call
    (hours for five 35000-pose tracks)."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    ln = np.asarray(line, dtype=float).reshape(-1, 2)
    if len(ln) < 2:
        return np.full(len(pts), math.inf)
    a, d = ln[:-1], ln[1:] - ln[:-1]
    len2 = (d * d).sum(axis=1)
    safe = np.where(len2 == 0, 1.0, len2)
    out = np.empty(len(pts))
    for i in range(0, len(pts), chunk):
        q = pts[i:i + chunk, None, :] - a[None, :, :]
        u = np.clip(np.where(len2 == 0, 0.0, (q * d[None, :, :]).sum(axis=2) / safe), 0.0, 1.0)
        diff = q - u[:, :, None] * d[None, :, :]
        out[i:i + chunk] = np.sqrt((diff * diff).sum(axis=2)).min(axis=1)
    return out


def _thin(track, step=0.005):
    """Keep a pose only when it is at least `step` m from the last kept one (and always the last pose). The pose stream is ~250 Hz and the
    robot waits at checkpoints, so a 35000-pose track holds only a few thousand distinct points; the path-deviation figures change by
    less than `step`."""
    if len(track) < 3:
        return list(track)
    kept = [track[0]]
    for p in track[1:-1]:
        if math.dist(p, kept[-1]) >= step:
            kept.append(p)
    kept.append(track[-1])
    return kept


def spread_report(table, mission):
    """Run-to-run spread over the passed runs: mission time, final pose, path deviation from the reference run.

    Reference run = the first passed run. Path deviation of run k = distance from each of its poses to the polyline of the
    reference (median and maximum), and the reverse maximum, so a shortcut or a detour shows in at least one direction."""
    name = mission["robot"]["name"]
    ok = [r for r in table["runs"] if r["status"] == "passed"]
    rep = {"reference_run": ok[0]["index"] if ok else None, "passed_runs": [r["index"] for r in ok],
           "mission_time": table["summary"]["mission_time"], "mission_time_moving": table["summary"]["mission_time_moving"],
           "p1_reference": P1_REFERENCE}
    tracks = {r["index"]: [(x, y) for _, x, y in _poses(Path(r["run_dir"]) / "run_record.jsonl", name)] for r in ok}
    finals = {i: t[-1] for i, t in tracks.items() if t}
    pairs = [math.dist(a, b) for i, a in finals.items() for j, b in finals.items() if i < j]
    rep["final_pose"] = {"by_run": {str(i): list(p) for i, p in finals.items()},
                         "max_pair_distance_m": max(pairs) if pairs else 0.0}
    dev = []
    if ok:
        ref = _thin(tracks[ok[0]["index"]])
        for r in ok:
            t = _thin(tracks[r["index"]])
            d = sorted(float(x) for x in _dists_to_polyline(t, ref))
            back = float(_dists_to_polyline(ref, t).max()) if len(t) > 1 else math.inf
            dev.append({"index": r["index"], "median_m": d[len(d) // 2] if d else None, "max_m": d[-1] if d else None,
                        "reverse_max_m": back})
    rep["path_deviation"] = dev
    rep["markdown"] = _spread_markdown(table, rep)
    return rep


def _spread_markdown(table, rep):
    s = table["summary"]
    mm = lambda m: "-" if m is None else f"{m * 1000:.1f} mm"      # noqa: E731
    lines = [f"# Spread report: {table['name']}", "",
             f"{s['passed']} of {s['planned']} runs passed; the figures below use the passed runs. Reference run: {rep['reference_run']}.", ""]
    for key, label in (("mission_time", "Mission time (from the first pose row)"), ("mission_time_moving", "Mission time (from first motion)")):
        st = rep[key]
        if st:
            lines.append(f"- {label}: median {st['median']:.2f} s, worst {st['worst']:.2f} s, spread {st['spread']:.3f} s, sd {st['sd']:.3f} s")
    fp = rep["final_pose"]
    lines.append(f"- Final pose: largest distance between two runs {mm(fp['max_pair_distance_m'])}")
    if rep["path_deviation"]:
        meds = [d["median_m"] for d in rep["path_deviation"] if d["index"] != rep["reference_run"]]
        mx = [max(d["max_m"], d["reverse_max_m"]) for d in rep["path_deviation"] if d["index"] != rep["reference_run"]]
        if meds:
            lines.append(f"- Path deviation from the reference run: median of medians {mm(statistics.median(meds))}, worst {mm(max(mx))}")
    p = rep["p1_reference"]
    lines += ["", "## Against the P1 numbers (no Nav2, no LiDAR, other route)",
              f"P1 mode B ({p['runs']} runs): mission time sd {p['mission_time_sd_s']} s, final pose largest pair {p['final_pose_max_pair_mm']} mm, "
              f"trajectory vs run 0 median {p['trajectory_vs_run0_median_mm']} mm and worst {p['trajectory_vs_run0_worst_mm']} mm."]
    return "\n".join(lines) + "\n"
