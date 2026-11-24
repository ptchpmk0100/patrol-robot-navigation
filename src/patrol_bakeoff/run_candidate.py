"""One candidate as a command: python -m patrol_bakeoff.run_candidate NAME --recording DIR --out traj.tum

Contract every candidate follows (also the ones wrapped later for ROS nodes): read only the recording folder (never the ground truth), write a TUM
trajectory (t in simulation seconds, pose of the LiDAR frame relative to its first scan) and exit 0. The harness measures time and CPU from outside.
"""
import argparse
import sys

from .candidates import RUNNERS
from .geometry import mat_to_tum_row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate", choices=sorted(RUNNERS))
    ap.add_argument("--recording", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    traj = RUNNERS[args.candidate](args.recording)
    with open(args.out, "w") as f:
        for t, T in traj:
            f.write(mat_to_tum_row(t, T))
    print(f"{args.candidate}: {len(traj)} poses", file=sys.stderr)


if __name__ == "__main__":
    main()
