#!/usr/bin/env python3
"""Demo video v2 (tickets 25, F2): the stack (Nav2 baseline unless --command-extra says otherwise) patrols the factory showcase floor; an oblique spectator camera and a chase camera on the
robot record the run, and what the robot senses and plans (LiDAR scan, planned path, trail, checkpoints, status) is drawn onto the frames.

  python3 tools/make_demo_video.py              patrol with the cameras, overlay, then ffmpeg into outputs/demo/<time>/patrol.mp4
  python3 tools/make_demo_video.py --no-video   only the patrol (proof that the floor loads headless and the baseline completes on it)

Both modes judge the run with the independent evaluator (patrol_eval) on the ground-truth record and exit 0 only if the verdict is a pass
(and, with video, the frames show a lit scene in which something moves, the overlay is visible, and the mp4 exists). The showcase floor is
for the demo only; it is never part of the benchmark numbers. The third-party meshes come from tools/fetch_showcase_assets.py.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_eval import evaluate  # noqa: E402
from patrol_worlds import demo  # noqa: E402
from patrol_worlds.showcase import check_frames  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--no-video", action="store_true")
ap.add_argument("--cap-s", type=float, default=900.0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--from", dest="from_dir", help="re-render the overlay of an existing demo folder (its run/ is only read) into a new folder, without simulating")
ap.add_argument("--fps", type=int, default=15, help="playback rate; the cameras record 15 frames per simulated second (real time at 15)")
ap.add_argument("--command-extra", action="append", default=[], help="extra arguments for tools/run_world_once.py (the stack to show)")
args = ap.parse_args()
out = ROOT / "outputs" / "demo" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
run = Path(args.from_dir).resolve() / "run" if args.from_dir else out / "run"
cmd = ["python3", str(ROOT / "tools" / "run_world_once.py"), "--showcase", "--seed", str(args.seed), "--run-dir", str(run), "--cap-s", str(args.cap_s), *args.command_extra]
if not args.no_video:
    cmd.append("--video")
if args.from_dir:
    rc = 0
    print(f"make_demo_video: re-rendering the overlay of {run}", flush=True)
else:
    print("make_demo_video:", " ".join(cmd), flush=True)
    run.mkdir()
    rc = subprocess.run(cmd).returncode
    print(f"make_demo_video: run_world_once exit {rc}")
fails = []
if rc != 0:
    fails.append(f"the stack did not finish the mission (run_world_once exit {rc})")
spec = json.loads((run / "showcase" / "mission.json").read_text())
rec = run / "run_record.jsonl"
verdict = None
if rec.exists():
    verdict = evaluate(spec, str(rec))
    (out / "verdict.json").write_text(json.dumps(verdict, indent=1, default=str) + "\n")
    print(f"make_demo_video: verdict pass={verdict['pass']} reasons={verdict['reasons']} mission_time={verdict.get('mission_time')} "
          f"collisions={verdict.get('collisions')} min_clearance={verdict.get('min_clearance')}")
    if not verdict["pass"]:
        fails.append(f"evaluator verdict is not a pass: {verdict['reasons']}")
else:
    fails.append("no run record")
if not args.no_video:
    frames = run / "frames"
    chase = run / "frames_chase"
    n = len(list(frames.glob("frame_*.png"))) if frames.exists() else 0
    nc = len(list(chase.glob("frame_*.png"))) if chase.exists() else 0
    print(f"make_demo_video: {n} camera frames, {nc} chase frames")
    bad = check_frames(frames.glob("frame_*.png"), min_frames=100) if n else ["no frames"]
    bad += [f"chase camera: {b}" for b in (check_frames(chase.glob("frame_*.png"), min_frames=100) if nc else ["no frames"])]
    fails.extend(f"frames: {b}" for b in bad)
    if not bad:
        short = demo.stream_shortfall(demo.load_frames(frames), demo.load_frames(chase))
        print(f"make_demo_video: the chase camera's last frame is {short:.1f} s before the spectator's")
        if short > 2.0:
            fails.append(f"the chase camera stream ends {short:.1f} s before the spectator stream (recorder fell behind)")
    if not bad and not fails and verdict is not None:
        note = f"Independent evaluator: {'PASS' if verdict['pass'] else 'FAIL'}, {verdict['collisions']} collisions"
        count, samples = demo.render(run, spec, out / "overlay", final_note=note)
        cover = [demo.overlay_coverage(a, b) for a, b in samples]
        print(f"make_demo_video: overlay drawn on {count} frames, changed pixels per sample {[round(c, 4) for c in cover]}")
        if sum(c > 0.003 for c in cover) < len(cover) * 0.6:
            fails.append(f"the overlay is hardly visible in the frames (changed pixels {[round(c, 4) for c in cover]})")
        fails.extend(f"final frames: {b}" for b in check_frames((out / "overlay").glob("frame_*.png"), min_frames=100))
        mp4 = out / "patrol.mp4"
        if not fails:
            ff = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(out / "overlay" / "frame_%06d.png"),
                                 "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(mp4)])
            if ff.returncode != 0 or not mp4.exists() or mp4.stat().st_size < 10_000:
                fails.append("ffmpeg did not produce a video")
            else:
                print(f"make_demo_video: {mp4} ({mp4.stat().st_size / 1e6:.1f} MB, {count / args.fps:.0f} s)")
print(f"make_demo_video: folder {out}")
if fails:
    for f in fails:
        print("FAIL:", f)
    sys.exit(1)
print("make_demo_video: ok")
