#!/usr/bin/env python3
"""Demo video v1 (ticket 25): the Nav2 baseline patrols the hand-built showcase floor; a spectator camera in the world records the run.

  python3 tools/make_demo_video.py              patrol with the camera, then ffmpeg the frames into outputs/demo/<time>/patrol.mp4
  python3 tools/make_demo_video.py --no-video   only the patrol (proof that the floor loads headless and the baseline completes on it)

Both modes judge the run with the independent evaluator (patrol_eval) on the ground-truth record and exit 0 only if the verdict is a pass
(and, with video, the mp4 exists). The showcase floor is for the demo only; it is never part of the benchmark numbers.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from patrol_eval import evaluate  # noqa: E402
from patrol_worlds.showcase import check_frames  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--no-video", action="store_true")
ap.add_argument("--cap-s", type=float, default=900.0)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--fps", type=int, default=15, help="playback rate; the camera records 15 frames per simulated second (real time at 15)")
args = ap.parse_args()
out = ROOT / "outputs" / "demo" / time.strftime("%Y%m%d-%H%M%S")
out.mkdir(parents=True)
cmd = ["python3", str(ROOT / "tools" / "run_world_once.py"), "--showcase", "--seed", str(args.seed), "--run-dir", str(out / "run"), "--cap-s", str(args.cap_s)]
if not args.no_video:
    cmd.append("--video")
print("make_demo_video:", " ".join(cmd), flush=True)
(out / "run").mkdir()
rc = subprocess.run(cmd).returncode
print(f"make_demo_video: run_world_once exit {rc}")
fails = []
if rc != 0:
    fails.append(f"the stack did not finish the mission (run_world_once exit {rc})")
spec = json.loads((out / "run" / "showcase" / "mission.json").read_text())
rec = out / "run" / "run_record.jsonl"
if rec.exists():
    v = evaluate(spec, str(rec))
    (out / "verdict.json").write_text(json.dumps(v, indent=1, default=str) + "\n")
    print(f"make_demo_video: verdict pass={v['pass']} reasons={v['reasons']} mission_time={v.get('mission_time')} "
          f"collisions={v.get('collisions')} min_clearance={v.get('min_clearance')}")
    if not v["pass"]:
        fails.append(f"evaluator verdict is not a pass: {v['reasons']}")
else:
    fails.append("no run record")
if not args.no_video:
    frames = out / "run" / "frames"
    n = len(list(frames.glob("frame_*.png"))) if frames.exists() else 0
    print(f"make_demo_video: {n} frames")
    bad = check_frames(frames.glob("frame_*.png"), min_frames=100) if n else ["no frames"]
    fails.extend(f"frames: {b}" for b in bad)
    if not bad:
        mp4 = out / "patrol.mp4"
        ff = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i", str(frames / "frame_%06d.png"),
                             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(mp4)])
        if ff.returncode != 0 or not mp4.exists() or mp4.stat().st_size < 10_000:
            fails.append("ffmpeg did not produce a video")
        else:
            print(f"make_demo_video: {mp4} ({mp4.stat().st_size / 1e6:.1f} MB, {n / args.fps:.0f} s)")
print(f"make_demo_video: folder {out}")
if fails:
    for f in fails:
        print("FAIL:", f)
    sys.exit(1)
print("make_demo_video: ok")
