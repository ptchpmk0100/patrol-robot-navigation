# Patrol robot navigation

A simulated patrol robot on **ROS 2 Jazzy, Gazebo Harmonic and Nav2**. It maps a generated indoor floor with a 16-beam 3D LiDAR, localizes on the saved map, visits an ordered list of checkpoints, returns to its dock, and is scored by an evaluator that reads only a simulator ground-truth record. Own methods (a risk-aware planner plugin, a Voronoi patrol planner, a patrol behaviour tree, a watchdog) are measured against the Nav2 baseline on generated worlds, and negative results are kept in the tables.

The earlier warehouse project (MuJoCo, own mapping and planning) is kept in [docs/WAREHOUSE.md](docs/WAREHOUSE.md).

## Architecture

```mermaid
flowchart LR
    G["World generator<br>seeded SDF, rooms and doors"] --> SIM["Gazebo Harmonic<br>diff-drive robot, 3D LiDAR, IMU"]
    SIM --> REC["Ground-truth recorder<br>Gazebo transport only"]
    SIM --> PERC["Scan from the 3D cloud<br>EKF wheel + IMU"]
    PERC --> LOC["AMCL on the saved map<br>(localization monitor + recovery)"]
    LOC --> PLAN["Global planner<br>Smac 2D or risk-aware plugin"]
    PLAN --> CTRL["Rotation shim + regulated pure pursuit"]
    MAP["Voronoi graph of the map<br>(offline legs)"] -.-> PLAN
    BT["Patrol behaviour tree<br>go, inspect, retry, skip with reason, dock"] --> PLAN
    CTRL --> SAFE["Collision monitor, velocity smoother,<br>safety watchdog"]
    SAFE --> SIM
    REC --> EVAL["Independent evaluator<br>visits, collisions, clearance, idleness"]
```

The navigation stack has no write access to the run record; a status message from the stack never passes a check.

## Results (all simulated, CPU only, 12 cores)

**Sealed benchmark** (ticket 39): 10 world seeds generated once and committed only as a hash, stack frozen under the git tag `sealed-stack-v1`, 5 repeats per world, run once (outputs/sealed/20261124-214439). A failed start counts as a failed run.

| stack | runs passed | worlds all-pass | collisions | median mission time (s) | worst run (s) | time ratio vs baseline (median / worst world) | worst clearance (m) |
|---|---|---|---|---|---|---|---|
| Nav2 baseline (Smac 2D + shim + pure pursuit) | 47 / 50 | 9 / 10 | 0 | 112.1 | 140.5 | 1 | 0.031 |
| Risk-aware planner plugin | 47 / 50 (1 failed start) | 8 / 10 | 0 | 112.7 | 147.2 | 1.007 / 1.073 | 0.044 |
| Voronoi patrol legs | 49 / 50 | 9 / 10 | 0 | 136.2 | 154.2 | 1.151 / 1.290 (3 worlds over the 1.2 limit) | 0.017 |

Reading: the risk-aware plugin swaps in by configuration only, costs nothing in time and keeps the baseline's pass rate (the one extra miss is a simulator failed start). The Voronoi patrol is slower and, on both the development and the sealed worlds, passes with **less** clearance than waypoint following: it does not meet its own clearance criterion. Per-world tables: `outputs/sealed/20261124-214439/head_to_head_*.md`. The sealed Voronoi row measures the via-point design frozen under the tag (legs planned through Smac). The code on this branch has since changed to sending the Voronoi path straight to the controller, which has no sealed result.

**Development benchmark** (20 generated worlds x 5 repeats): baseline 97 / 100, risk-aware plugin 99 / 100, Voronoi via-point design 98 / 100, 0 collisions in all three. The later direct-path Voronoi design passes only 87 / 100 (0 collisions; `make check-voronoi-patrol` is red).

The baseline compared against here is the run `outputs/benchmarks/dev-20261123-213023` (worst clearance 0.076 m), which is local and not committed, so the two head-to-head checks do not run from a clean checkout. Baseline results differ between runs: the committed `benchmarks/dev_baseline.json`, measured earlier, has 100 / 100 and 0.063 m; a run from a clean clone on 2026-11-26 had 97 / 100 (2 failed starts, 1 failed run), 0 collisions and 0.079 m.

**3D odometry bake-off** (rule committed before any run; ATE against ground truth, seeds 1 to 3): rko-lio 0.386 m, kiss-icp 0.430 m, kiss-slam 0.441 m, all real time. Provisional choice rko-lio; fast-lio2 and glim were not run.

**Other checks** (each a `make` target): controller comparison (6 worlds x 3 repeats: MPPI 18 / 18 but 1.21 times slower than the shim + pure pursuit, so the baseline stays), safety (with the watchdog and the patrol behaviour tree on, both off by default, on world 101: a 5 s LiDAR gap did not end the mission in 8 of 8 runs, and a killed controller left the robot standing after 0.8 to 1.3 s, but `make check-safety` is red on that case, see below), patrol behaviour tree (skips with a recorded reason; `make check-bt` is red, see below).

## Known gaps

- Kidnap recovery passes `make check-kidnap` on the check's own seeds 300 to 304 (10 of 10 events, 16 to 44 s, limit 90 s) but not reliably elsewhere: on
  seeds 320 to 324, which nothing was tuned on, it recovered 8 of 10. In one run global relocalization failed and is not retried; in another the second
  kidnap came after the mission had ended and so tested nothing. The first of these runs also did not end in a safe stop. The recovery was not part of the sealed stacks.
- The Voronoi patrol criterion is not met by either design. Via points through Smac: 98 / 100 runs, worst clearance 0.027 m against the baseline's 0.076 m.
  Path sent straight to the controller: 87 / 100 runs, worst clearance 0.059 m, mission time ratio 1.011 median and 1.062 worst world. All 13 failed runs have a
  controller abort after repeated `collision ahead`; this path has no replanning or recovery, and a later leg starts where the missed stop is, not where the robot is.
  Both are written in Python and follow the mission's checkpoint order: they do not use `nav2-route-server`, pick no cycle and are not C++ plugins, as the plan had it.
- `make check-safety` is red on the killed-controller case in all 8 runs of 2026-11-26. The robot stands still within the 2 s limit, but the recording ends so soon afterwards that
  the braking falls into the last second the safe-stop rule looks at (0.08 to 0.30 m moved, limit 0.05 m). The two green runs of 2026-11-24 passed at 0.044 and 0.045 m.
- `make check-bt` is red: with a blocked corridor the dock was reached in 9 of 10 runs where it was reachable. In the other, two skipped checkpoints used up the time limit.
- The patrol behaviour tree shows no clear gain on the worlds where the baseline missed the dock (12 of 15 runs end at the dock against 10 of 15; one world got
  worse, 2 of 5 against 3 of 5). Under sensor faults it completes no extra case, and `check-faults` with the tree is red: in two cases the run hits the time limit
  because the tree keeps trying a checkpoint and leaves no time to return to the dock.
- The longer emergency-stop zone (`stack_estop_zone.yaml`) does not meet its target: halt clearance 0.248, 0.668, 0.708, 0.391 and 0.090 m in 5 runs, where at
  least 0.10 m is wanted in every run.
- `make check-plugin-swap` fails only on a wrong configuration, mismatched worlds or a plugin that did not load. It reports regressions and the 1.2 time limit but does not fail on them.
  The head-to-head tables also do not count a failed start or an abort against a planner.
- `fast-lio2` was not built (blocked), so `glim` was not run either, although the rule calls for it when every mean ATE is above 0.30 m. The 3D method choice stays provisional.
- The demo video has not been recorded. The reproduction from a clean checkout ran once, on the same machine.
- Reproduction of the development benchmark: `make check-benchmark-dev` (about 2 hours on a 12-core laptop).

## Commands

```bash
make setup test                 # Python environment and unit tests
make check-benchmark-dev        # 20 worlds x 5 repeats, baseline table
make check-bakeoff              # 3D odometry bake-off (recordings, replay, ATE, real-time factor)
make check-planner-core check-voronoi check-plugin-swap
make check-bt check-safety check-kidnap check-controllers check-benchmark-sealed
```

Third-party reference pictures are described, not committed.
