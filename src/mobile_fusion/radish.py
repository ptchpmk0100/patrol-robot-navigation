"""Replay a public CARMEN laser log through the project's mapping boundary.

Ticket 18. Data: Intel Research Lab (Seattle) raw log, provided by Dirk Haehnel
via Radish (the Robotics Data Set Repository), distributed by the University
of Freiburg SLAM benchmark under the Creative Commons Attribution License.
See data/ATTRIBUTION.md. The result is a qualitative map: no real-world pose
accuracy is claimed and no ground truth is used.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from mobile_fusion.mapping import OccupancyGrid
from mobile_fusion.warehouse import SensorFrame


ICP_RANGE_M = 8.0          # beams used for scan matching
ICP_REJECT_M = 0.3         # nearest-neighbour inlier gate
ICP_MIN_INLIERS = 30
ICP_ITERATIONS = 10
SCAN_STRIDE = 2            # current-scan point decimation for matching
SUBMAP_SCANS = 20          # recent corrected scans that form the matching submap
SUBMAP_STRIDE = 6          # submap point decimation for nearest-neighbour cost
INTEGRATE_EVERY = 5        # scans per occupancy update (Python ray caster)
BEAM_STRIDE = 2


@dataclass(frozen=True)
class ReplayReport:
    scan_count: int
    integrated_scans: int
    icp_accepted: int
    poses: np.ndarray        # corrected laser poses, one per scan
    odometry: np.ndarray     # raw logged laser poses
    occupancy: np.ndarray    # -1 unknown, 0 free, 1 occupied
    origin: np.ndarray
    resolution: float


def read_flaser(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (ranges[N, beams], logged laser poses[N, 3]) from FLASER lines."""
    ranges, poses = [], []
    with Path(path).open(encoding="ascii") as stream:
        for line in stream:
            if not line.startswith("FLASER "):
                continue
            fields = line.split()
            count = int(fields[1])
            ranges.append(np.asarray(fields[2:2 + count], dtype=float))
            poses.append(np.asarray(fields[2 + count:5 + count], dtype=float))
    return np.asarray(ranges), np.asarray(poses)


def _angles(beams: int) -> np.ndarray:
    # CARMEN default for a SICK LMS: 180 beams spanning -90..+89 degrees.
    return -math.pi / 2 + np.arange(beams) * (math.pi / beams)


def _relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pose of b expressed in the frame of a."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[:2] - a[:2]
    return np.array([c * dx + s * dy, -s * dx + c * dy,
                     (b[2] - a[2] + math.pi) % (2 * math.pi) - math.pi])


def _compose(a: np.ndarray, delta: np.ndarray) -> np.ndarray:
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * delta[0] - s * delta[1],
                     a[1] + s * delta[0] + c * delta[1],
                     (a[2] + delta[2] + math.pi) % (2 * math.pi) - math.pi])


def _points(ranges: np.ndarray, angles: np.ndarray) -> np.ndarray:
    valid = (ranges > 0.05) & (ranges < ICP_RANGE_M)
    return np.column_stack((ranges[valid] * np.cos(angles[valid]),
                            ranges[valid] * np.sin(angles[valid])))


def _to_world(pose: np.ndarray, points: np.ndarray) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return points @ np.array([[c, s], [-s, c]]) + pose[:2]


def _icp(reference: np.ndarray, current: np.ndarray,
         guess: np.ndarray) -> tuple[np.ndarray, bool]:
    """Point-to-point SE(2) ICP placing current (laser frame) onto reference
    points; `guess` is the odometry-predicted pose in the reference frame."""
    delta = guess.copy()
    if len(reference) < ICP_MIN_INLIERS or len(current) < ICP_MIN_INLIERS:
        return guess, False
    inliers = np.zeros(0, dtype=bool)
    reference_norm = np.sum(reference * reference, axis=1)
    for _ in range(ICP_ITERATIONS):
        c, s = math.cos(delta[2]), math.sin(delta[2])
        moved = current @ np.array([[c, s], [-s, c]]) + delta[:2]
        # |a-b|^2 = |a|^2 + |b|^2 - 2ab, as one matrix product.
        squared = (np.sum(moved * moved, axis=1)[:, None] + reference_norm[None, :]
                   - 2.0 * moved @ reference.T)
        nearest = np.argmin(squared, axis=1)
        inliers = squared[np.arange(len(moved)), nearest] < ICP_REJECT_M ** 2
        if np.count_nonzero(inliers) < ICP_MIN_INLIERS:
            return guess, False
        source, target = moved[inliers], reference[nearest[inliers]]
        source_mean, target_mean = source.mean(axis=0), target.mean(axis=0)
        covariance = (source - source_mean).T @ (target - target_mean)
        rotation = math.atan2(covariance[0, 1] - covariance[1, 0],
                              covariance[0, 0] + covariance[1, 1])
        c, s = math.cos(rotation), math.sin(rotation)
        step_t = target_mean - source_mean @ np.array([[c, s], [-s, c]])
        # Compose the incremental correction onto the running estimate.
        delta = np.array([c * delta[0] - s * delta[1] + step_t[0],
                          s * delta[0] + c * delta[1] + step_t[1],
                          delta[2] + rotation])
        if abs(rotation) < 2e-4 and np.linalg.norm(step_t) < 1e-3:
            break
    # Reject corrections that disagree wildly with odometry.
    if (np.linalg.norm(delta[:2] - guess[:2]) > 0.25 or
            abs((delta[2] - guess[2] + math.pi) % (2 * math.pi) - math.pi) > 0.2):
        return guess, False
    return delta, True


def replay_carmen(path: Path, *, resolution: float = 0.1) -> ReplayReport:
    ranges, logged = read_flaser(path)
    if len(ranges) == 0:
        raise ValueError("log contains no FLASER scans")
    angles = _angles(ranges.shape[1])
    poses = np.empty_like(logged)
    poses[0] = logged[0]
    accepted = 0
    # Scan-to-submap matching: align each scan (laser frame) to the world-frame
    # points of the last SUBMAP_SCANS corrected scans, seeded by odometry.
    submap: list[np.ndarray] = [_to_world(poses[0], _points(ranges[0], angles))]
    for index in range(1, len(ranges)):
        predicted = _compose(poses[index - 1], _relative(logged[index - 1], logged[index]))
        current = _points(ranges[index], angles)
        reference = np.concatenate(submap)[::SUBMAP_STRIDE]
        pose, ok = _icp(reference, current[::SCAN_STRIDE], predicted)
        accepted += int(ok)
        poses[index] = pose
        submap.append(_to_world(pose, current))
        if len(submap) > SUBMAP_SCANS:
            submap.pop(0)

    grid, integrated = build_map(ranges, poses, resolution=resolution)
    return ReplayReport(scan_count=len(ranges), integrated_scans=integrated,
                        icp_accepted=accepted, poses=poses, odometry=logged,
                        occupancy=grid.values(), origin=grid.origin,
                        resolution=resolution)


def build_map(ranges: np.ndarray, poses: np.ndarray, *,
              resolution: float = 0.1) -> tuple[OccupancyGrid, int]:
    """Integrate scans at the given poses through the project's OccupancyGrid."""
    angles = _angles(ranges.shape[1])
    margin = 8.0
    low = poses[:, :2].min(axis=0) - margin
    high = poses[:, :2].max(axis=0) + margin
    shape = tuple(int(v) for v in np.ceil((high - low) / resolution)[::-1])
    grid = OccupancyGrid(origin=tuple(low), resolution=resolution, shape=shape)
    beams = slice(None, None, BEAM_STRIDE)
    integrated = 0
    for index in range(0, len(ranges), INTEGRATE_EVERY):
        frame = SensorFrame(timestamp=float(index), wheel_delta=np.zeros(2), gyro_z=0.0,
                            lidar_angles=angles[beams], lidar_ranges=ranges[index][beams])
        grid.integrate(poses[index], frame)
        integrated += 1
    return grid, integrated


def save_map_png(report: ReplayReport, output: Path) -> None:
    from PIL import Image, ImageDraw

    values = report.occupancy
    rgb = np.full((*values.shape, 3), (28, 34, 44), dtype=np.uint8)
    rgb[values == 0] = (236, 239, 243)
    rgb[values == 1] = (22, 27, 34)
    image = Image.fromarray(np.flipud(rgb))
    draw = ImageDraw.Draw(image)
    cells = (report.poses[::10, :2] - report.origin) / report.resolution
    points = [(float(col), float(values.shape[0] - row)) for col, row in cells]
    draw.line(points, fill=(37, 150, 190), width=1)
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


def main() -> None:
    import argparse
    import json

    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=root / "data" / "intel_raw.carmen")
    parser.add_argument("--png", type=Path, default=root / "outputs" / "real_scan_intel.png")
    parser.add_argument("--compare", action="store_true",
                        help="also render the raw-odometry map for comparison")
    args = parser.parse_args()
    report = replay_carmen(args.log)
    save_map_png(report, args.png)
    if args.compare:
        ranges, logged = read_flaser(args.log)
        grid, _ = build_map(ranges, logged, resolution=report.resolution)
        raw = ReplayReport(scan_count=report.scan_count, integrated_scans=0,
                           icp_accepted=0, poses=logged, odometry=logged,
                           occupancy=grid.values(), origin=grid.origin,
                           resolution=report.resolution)
        save_map_png(raw, args.png.with_name(args.png.stem + "_odometry.png"))
    print(json.dumps({"scans": report.scan_count, "integrated": report.integrated_scans,
                      "icp_accepted": report.icp_accepted,
                      "occupied_cells": int(np.count_nonzero(report.occupancy == 1)),
                      "map": str(args.png)}))


if __name__ == "__main__":
    main()
