#!/usr/bin/env python3
"""check-bakeoff (ticket 28): the 3D odometry bake-off harness. Runs each candidate on the rule's seeds and exits nonzero if a result lacks
error, real-time factor or CPU use, or if the rule file is not committed before the results.

Per seed: (1) record the ticket 19 mapping drive on a generated world with the 3D cloud and IMU logged (outputs/bakeoff/recordings/seed<k>, reused
if it exists); (2) feed the identical recording to every candidate as a separate process (patrol_bakeoff.run_candidate), timed and CPU-measured from
outside; (3) score the trajectory against the simulator's ground truth with evo_ape (3D, placed by the first ground-truth pose only).
The rule (acceptance/bakeoff_rule.json) is fixed and committed before any result; its sha256 is recorded in summary.json. This ticket only
measures; the choice is made in ticket 30 with the decide() function of patrol_bakeoff.rule over all candidates.
--dev runs on seeds outside the rule's (smoke tests and settings), writes under outputs/bakeoff-dev and skips the rule-before-results check.
Output: outputs/bakeoff/<time>/summary.json and per candidate and seed: traj.tum, result.json, candidate.log.
"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_bakeoff import harness, rule as rulemod, score  # noqa: E402
from patrol_bakeoff.candidates import RUNNERS  # noqa: E402
from patrol_bakeoff.recording import read_meta  # noqa: E402

EVO_BIN = Path(os.environ.get("PATROL_EVO_BIN_DIR", Path.home() / ".local/share/patrol-evo-venv/bin"))
ROBOT = "patrol_bot"

ap = argparse.ArgumentParser()
ap.add_argument("--candidates", default=",".join(sorted(RUNNERS)))
ap.add_argument("--seeds", default="", help="default: the seeds of the rule file")
ap.add_argument("--dev", action="store_true", help="development seeds and folders; not a bake-off result")
ap.add_argument("--cap-s", type=float, default=700.0, help="wall-clock cap of the recording drive per seed")
ap.add_argument("--candidate-cap-s", type=float, default=1800.0)
ap.add_argument("--out-root", default="", help="default outputs/bakeoff (outputs/bakeoff-dev with --dev)")
args = ap.parse_args()

rule = rulemod.load_rule(ROOT)
out_root = ROOT / (args.out_root or ("outputs/bakeoff-dev" if args.dev else "outputs/bakeoff"))
seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else list(rule["seeds"])
if not args.dev and seeds != rule["seeds"]:
    sys.exit(f"check-bakeoff: seeds {seeds} differ from the rule's {rule['seeds']}; use --dev for other seeds")
names = args.candidates.split(",")
unknown = [n for n in names if n not in RUNNERS]
if unknown:
    sys.exit(f"check-bakeoff: no runner for {unknown}; known {sorted(RUNNERS)}")
if not (EVO_BIN / "evo_ape").exists():
    sys.exit(f"check-bakeoff: evo not found in {EVO_BIN} (uv venv ~/.local/share/patrol-evo-venv && uv pip install evo)")
fails = []


def fail(msg):
    fails.append(msg)
    print("FAIL:", msg, flush=True)


if not args.dev:
    for p in rulemod.verify_rule_committed(ROOT, out_root):
        fail(p)
    if fails:
        sys.exit("check-bakeoff: the rule must be committed before any result exists")

stamp = time.strftime("%Y%m%d-%H%M%S")
run_dir = out_root / stamp
run_dir.mkdir(parents=True, exist_ok=False)
rec_root = out_root / "recordings"
rec_root.mkdir(parents=True, exist_ok=True)
head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
dirty = bool(subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip())
summary = {"generated": stamp, "dev": args.dev, "rule_sha256": rulemod.rule_sha256(ROOT), "code_head": head, "code_dirty": dirty,
           "seeds": seeds, "candidates": {n: {} for n in names}, "recordings": {}, "decision": None}

for seed in seeds:
    rec = rec_root / f"seed{seed}"
    if not (rec / "sensors" / "meta.json").exists():
        from patrol_bakeoff.record import record_seed
        print(f"seed {seed}: recording the drive ...", flush=True)
        info = record_seed(seed, rec, args.cap_s)
        print(f"seed {seed}: recording {'ok' if info['ok'] else 'FAILED'} ({info['wall_s']} s, {info['mission_result']})", flush=True)
        if not info["ok"]:
            fail(f"seed {seed}: the recording drive failed ({info}); folder {rec}")
            continue
    meta = read_meta(rec / "sensors")
    duration = (meta["last_t_ns"] - meta["first_t_ns"]) * 1e-9
    summary["recordings"][str(seed)] = {"scans": meta["scans"], "imu": meta["imu"], "sensor_s": round(duration, 2), "folder": str(rec)}
    for name in names:
        d = run_dir / name / f"seed{seed}"
        d.mkdir(parents=True)
        t = harness.run_measured(harness.candidate_cmd(name, rec / "sensors", d / "traj.tum", ROOT), env=harness.candidate_env(ROOT),
                                 log_path=d / "candidate.log", cap_s=args.candidate_cap_s)
        row = {"seed": seed, "exit": t["exit"], "timed_out": t["timed_out"], "wall_s": round(t["wall_s"], 2), "cpu_s": round(t["cpu_s"], 2),
               "sensor_s": round(duration, 2), "real_time_factor": round(duration / t["wall_s"], 3) if t["wall_s"] > 0 else None,
               "cpu_cores": round(t["cpu_s"] / duration, 3) if duration > 0 else None}
        if t["exit"] != 0 or not (d / "traj.tum").exists():
            fail(f"{name} seed {seed}: the candidate exited {t['exit']}{' (timed out)' if t['timed_out'] else ''}; see {d / 'candidate.log'}")
        else:
            try:
                row.update(score.score_trajectory(d / "traj.tum", rec / "run_record.jsonl", ROBOT, meta, d / "evo", EVO_BIN))
            except Exception as e:                      # evo failure or a diverged trajectory: the result lacks its error
                row["error"] = f"scoring failed: {e}"
        (d / "result.json").write_text(json.dumps(row, indent=1) + "\n")
        summary["candidates"][name][str(seed)] = row
        missing = [k for k in ("ate_rmse", "real_time_factor", "cpu_cores") if row.get(k) is None]
        if missing:
            fail(f"{name} seed {seed}: the result lacks {missing} ({row.get('error', '')})")
        print(f"{name} seed {seed}: ate_rmse {row.get('ate_rmse')}, real-time factor {row['real_time_factor']}, cpu cores {row['cpu_cores']}, "
              f"coverage {row.get('coverage')}", flush=True)

for name in names:      # every seed of every candidate must be present
    for seed in seeds:
        if str(seed) not in summary["candidates"][name]:
            fail(f"{name} seed {seed}: no result")
(run_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
print(f"check-bakeoff: folder {run_dir}")
if fails:
    print(f"check-bakeoff: {len(fails)} failure(s)")
    sys.exit(1)
print("check-bakeoff: ok")
