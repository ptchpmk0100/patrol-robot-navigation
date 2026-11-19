#!/usr/bin/env python3
"""check-replay (ticket 27, warning only): re-run recorded command logs in lockstep and compare with the originals.

For each of 5 recorded runs of the fixed world: a paused simulator is stepped by hand (10 physics steps per request, 10 ms settle
pause after each command), the recorded velocity commands are published at their recorded sim times, the recorder writes a new
run record, and the independent evaluator and a pose-by-pose comparison judge it against the original.
A mismatch (different verdict, or a trajectory further than 0.05 m from the original) is printed as a WARNING with its size.

Exit status: 1 only on a crash: a replay cannot be run (simulator did not start, clock stalled, wall cap, fewer than 5 recorded
runs, a record without commands), or the check is blind (a deliberately perturbed replay, linear speed x 0.8 of run 0, does not
come out clearly further from the original than the plain replay). Otherwise 0, whatever the warnings say.
Output: outputs/replay/<time>/ (replay-NN/, perturbed-00/, each with run_record.jsonl and compare.json; summary.json, summary.md).
"""
import argparse, json, os, signal, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_replay import ReplayError, WARN_DIFF_M, command_schedule, compare, perturb_linear, replay_lockstep, summarise_replays  # noqa: E402
from patrol_replay.core import _bot_track  # noqa: E402

SIM = ROOT / "ros2_ws/src/patrol_sim"
MISSION = SIM / "missions/patrol_fixed.json"
PERTURB = 0.8


def stop_group(proc, wait_s):
    for sig, w in ((signal.SIGINT, wait_s), (signal.SIGKILL, 10)):
        try:
            os.killpg(proc.pid, sig)
            proc.wait(timeout=w)
            break
        except (subprocess.TimeoutExpired, ProcessLookupError):
            continue
    try:
        os.killpg(proc.pid, signal.SIGKILL)         # anything that outlived the leader
    except ProcessLookupError:
        pass


def replay_one(args):
    """Child mode: one replay in a fresh process, so every replay has its own Gazebo transport and partition."""
    from patrol_replay.gzworld import GzWorld
    spec = json.loads(MISSION.read_text())
    rec = Path(args.record)
    header = json.loads(rec.read_text().split("\n", 1)[0])
    sched = command_schedule(rec)
    if args.scale != 1.0:
        sched = perturb_linear(sched, args.scale)
    end_t = max(_bot_track(rec, spec["robot"]["name"]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    tag = f"replay-{os.getpid()}"
    os.environ["GZ_PARTITION"] = tag
    env = dict(os.environ, GZ_SIM_RESOURCE_PATH=f"{SIM / 'models'}:{SIM / 'models_fuel'}")
    gz = subprocess.Popen(["gz", "sim", "-s", "--headless-rendering", "-v", "1", "--seed", str(header["seed"]), str(SIM / "worlds" / f"{spec['world']}.sdf")],
                          env=env, stdout=open(out / "gz.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    recorder = subprocess.Popen([sys.executable, str(SIM / "scripts/recorder.py"), "--world", spec["world"], "--seed", str(header["seed"]),
                                 "--out", str(out / "run_record.jsonl"), "--physics-dt", str(header["physics_dt"])],
                                env=env, stdout=open(out / "recorder.log", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    info = {"commands_scheduled": len(sched), "scale": args.scale}
    try:
        world = GzWorld(spec["world"], header["physics_dt"], time.time() + args.cap_s)
        world.wait_ready(90)
        time.sleep(3.0)                              # the recorder looks for topics every 0.5 s; no row may be missed
        replay_lockstep(sched, world, dt=header["physics_dt"], end_t=end_t)
        time.sleep(1.0)
        info["stalls"] = world.stalls
    finally:
        stop_group(recorder, 20)
        stop_group(gz, 30)
    harness = [json.loads(l) for l in (out / "run_record.jsonl").read_text().splitlines() if '"harness"' in l[:30]]
    info["commands_recorded"] = harness[-1]["commands"] if harness else None
    (out / "replay_info.json").write_text(json.dumps(info, indent=1) + "\n")


def strays():
    out = subprocess.run("ps -eo pid,args | grep -E '[g]z sim|[r]uby.*gz|[r]ecorder.py'", shell=True, capture_output=True, text=True).stdout
    return [l for l in out.splitlines() if l.strip()]


def child(record, out, scale, cap_s):
    r = subprocess.run([sys.executable, __file__, "--one", "--record", str(record), "--out", str(out), "--scale", str(scale), "--cap-s", str(cap_s)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise ReplayError(f"replay of {record} crashed (exit {r.returncode}):\n{(r.stdout + r.stderr)[-1500:]}")
    return json.loads((Path(out) / "replay_info.json").read_text())


def judged(record, out, info):
    c = compare(record, Path(out) / "run_record.jsonl", json.loads(MISSION.read_text()))
    if info["commands_recorded"] != info["commands_scheduled"] and info["scale"] == 1.0:
        c["warnings"].append(f"the replay delivered {info['commands_recorded']} commands, the log has {info['commands_scheduled']}")
    c["replay_info"] = info
    (Path(out) / "compare.json").write_text(json.dumps(c, indent=1) + "\n")
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="campaign folder with run-00 .. run-04 (default: the newest patrol_fixed campaign)")
    ap.add_argument("--cap-s", type=float, default=900.0, help="wall-clock cap per replay")
    ap.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--record", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    ap.add_argument("--scale", type=float, default=1.0, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.one:
        return replay_one(args)
    src = Path(args.source) if args.source else sorted((ROOT / "outputs/campaigns").glob("patrol_fixed-*"))[-1]
    records = [src / f"run-{i:02d}" / "run_record.jsonl" for i in range(5)]
    missing = [str(r) for r in records if not r.exists()]
    if missing:
        raise ReplayError("needs 5 recorded runs, missing: " + ", ".join(missing))
    out = ROOT / "outputs/replay" / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=False)
    before = strays()
    print(f"check-replay: source {src}\ncheck-replay: output {out}", flush=True)
    results = []
    for i, rec in enumerate(records):
        t0 = time.time()
        info = child(rec, out / f"replay-{i:02d}", 1.0, args.cap_s)
        c = judged(rec, out / f"replay-{i:02d}", info)
        results.append(c)
        t = c["trajectory"]
        print(f"replay-{i:02d}: verdict {'same' if c['verdict_match'] else 'DIFFERENT'}, max diff {t['max_diff_m']:.4f} m, median {t['median_diff_m']:.4f} m, "
              f"coverage {t['coverage']:.3f}, mission time diff {c['mission_time_diff_s']}, wall {time.time() - t0:.0f} s", flush=True)
        for w in c["warnings"]:
            print(f"  WARNING: {w}", flush=True)
    info = child(records[0], out / "perturbed-00", PERTURB, args.cap_s)
    pert = judged(records[0], out / "perturbed-00", info)
    print(f"perturbed-00 (linear speed x {PERTURB}): max diff {pert['trajectory']['max_diff_m']:.4f} m, verdict {'same' if pert['verdict_match'] else 'DIFFERENT'}", flush=True)
    s = summarise_replays(results, pert, results[0])
    s.update({"source": str(src), "warn_limit_m": WARN_DIFF_M, "perturb_factor": PERTURB, "stray_processes_after": [l for l in strays() if l not in before]})
    (out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    (out / "summary.md").write_text(
        f"# check-replay\n\nsource {src}\n\n| run | verdict | max diff m | median diff m | warnings |\n|---|---|---|---|---|\n" +
        "".join(f"| {i:02d} | {'same' if c['verdict_match'] else 'DIFFERENT'} | {c['trajectory']['max_diff_m']:.4f} | {c['trajectory']['median_diff_m']:.4f} | {len(c['warnings'])} |\n"
                for i, c in enumerate(results)) +
        f"\nperturbed run 0 (linear x {PERTURB}): max diff {pert['trajectory']['max_diff_m']:.4f} m. Check is blind: {s['blind']}.\n"
        f"Held on all {s['replays']} runs: {s['held']}. Warnings: {s['warnings']}. Largest difference {s['max_diff_m']:.4f} m (limit {WARN_DIFF_M} m).\n")
    print(f"check-replay: held on the full stack: {s['held']} ({s['replays']} runs, {s['warnings']} warning(s), largest difference {s['max_diff_m']:.4f} m)")
    if s["stray_processes_after"]:
        raise ReplayError("stray processes left behind:\n" + "\n".join(s["stray_processes_after"][:5]))
    if s["blind"]:
        raise ReplayError(f"the check is blind: the perturbed replay differs by {s['perturbed_max_diff_m']} m, not clearly more than the plain one")
    print("check-replay: ok (mismatches, if any, are warnings; see summary.md)")


if __name__ == "__main__":
    try:
        main()
    except ReplayError as e:
        print(f"check-replay: CRASH: {e}", file=sys.stderr)
        sys.exit(1)
