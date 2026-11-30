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

[Current demo video](media/patrol_demo_v4.mp4): a single recorded run with the behaviour tree, `config/stack_risk_planner.yaml` and watchdog on passed the evaluator with 0 collisions, a 173.7 s mission and 0.44 m minimum clearance. It was recorded at commit `af4af06`. Mesh attribution is in [assets/ATTRIBUTION.md](assets/ATTRIBUTION.md).

## Results (all simulated, CPU only, 12 cores)

**Sealed benchmark** (ticket 39): 10 world seeds generated once and committed only as a hash, stack frozen under the git tag `sealed-stack-v1`, 5 repeats per world, run once (outputs/sealed/20261124-214439). A failed start counts as a failed run.

| stack | runs passed | worlds all-pass | collisions | median mission time (s) | worst run (s) | time ratio vs baseline (median / worst world) | worst clearance (m) |
|---|---|---|---|---|---|---|---|
| Nav2 baseline (Smac 2D + shim + pure pursuit) | 47 / 50 | 9 / 10 | 0 | 112.1 | 140.5 | 1 | 0.031 |
| Risk-aware planner plugin | 47 / 50 (1 failed start) | 8 / 10 | 0 | 112.7 | 147.2 | 1.007 / 1.073 | 0.044 |
| Voronoi patrol legs | 49 / 50 | 9 / 10 | 0 | 136.2 | 154.2 | 1.151 / 1.290 (3 worlds over the 1.2 limit) | 0.017 |

Reading: the risk-aware plugin swaps in by configuration only, costs nothing in time and keeps the baseline's pass rate (the one extra miss is a simulator failed start). The Voronoi patrol is slower and, on both the development and the sealed worlds, passes with **less** clearance than waypoint following: it does not meet its own clearance criterion. Per-world tables: `outputs/sealed/20261124-214439/head_to_head_*.md`. The sealed Voronoi row measures the via-point design frozen under the tag (legs planned through Smac), which is also the design on this branch.

**Development benchmark** (20 generated worlds x 5 repeats): baseline 97 / 100, risk-aware plugin 99 / 100, Voronoi via-point design 98 / 100, 0 collisions in all three. A later design that sent the Voronoi path straight to the controller passed only 87 / 100 (0 collisions) and was reverted.

The baseline compared against here is the run of 2026-11-23 (worst clearance 0.076 m), whose tables and planner log lines are committed under `benchmarks/h2h_baseline/`. Baseline results differ between runs: the committed `benchmarks/dev_baseline.json`, measured earlier, has 100 / 100 and 0.063 m; a run from a clean clone on 2026-11-26 had 97 / 100 (2 failed starts, 1 failed run), 0 collisions and 0.079 m.

**3D odometry bake-off** (rule committed before any run; ATE against ground truth, seeds 1 to 3): rko-lio 0.386 m, kiss-icp 0.430 m, kiss-slam 0.441 m, all real time. Chosen: rko-lio (accepted as final on 2026-11-30); fast-lio2 and glim were not run.

**Other checks** (each a `make` target): controller comparison (6 worlds x 3 repeats: MPPI 18 / 18 but 1.21 times slower than the shim + pure pursuit, so the baseline stays); safety (with the watchdog and patrol behaviour tree on, both off by default, on world 101: `make check-safety` passed in one run at `3c50d67`); patrol behaviour tree (skips with a recorded reason; `make check-bt` passed in one run at `3c50d67`, with the dock reached in 10 / 10 cases). The two later commits change only kidnap recovery.

## Known gaps

- Kidnap recovery is red. A single `make check-kidnap` run recovered 8 of 9 events within 90 s with 0 collisions; a single run on unseen seeds 340 to 344 recovered 9 of 10. Seed 303 was teleported in the last seconds after the dock was marked visited, so the mission ended before recovery. Seed 304 ended before its second planned teleport, which the check counts as a failure. On seed 340 the localization monitor declared itself localized at a 0.905 hit ratio despite about 14 m true error; recovery took 104.6 s. Neither unrecovered event involved a safety-layer-throttled turn. The recovery was not part of the sealed stacks.
- When the nearest laser return is below 0.64 m and a turn is not possible, recovery first drives a short arc away. Post-safety-layer records show 2 direction changes across 182 escape commands in those two runs, a lower bound. The direction is forgotten once clearance reaches 0.64 m, and rear-corner obstacles fall outside both sensing sectors; no failure from that blind spot was observed.
- The Voronoi patrol criterion is not met by either design. Via points through Smac: 98 / 100 runs, worst clearance 0.027 m against the baseline's 0.076 m.
  Path sent straight to the controller (tried after the sealed run, then reverted): 87 / 100 runs, worst clearance 0.059 m, mission time ratio 1.011 median and 1.062 worst world. All 13 failed runs have a
  controller abort after repeated `collision ahead`; this path has no replanning or recovery, and a later leg starts where the missed stop is, not where the robot is.
  Work on it stopped here. Both are written in Python and follow the mission's checkpoint order: they do not use `nav2-route-server`, pick no cycle and are not C++ plugins, as the plan had it.
- In a single behaviour-tree fault run, `tools/run_faults_check.sh --command-extra=--bt` passed. The two wedged-robot cases ended in a safe stop at about 232 s of 240 s, but did not complete the mission; the wedge cause is not fixed, and a very slow start-up could still exceed the limit. The check without the tree was not rerun.
- The behaviour tree now aims to finish 15 s, or 10 percent of the limit if smaller, before the mission deadline. A dock reachable only in that margin is given up. Inspection and retry waits do not check the deadline, though they take at most a few seconds with current specs, and `end_margin_s` is not validated against negative or NaN values.
- On the three dynamic worlds where the stored baseline missed the dock, behaviour-tree runs completed 15 / 15 against the baseline's 10 / 15: movers s200 5 / 5 against 4 / 5 (`outputs/dynamic/20261126-144645`), movers s203 5 / 5 against 3 / 5 (`outputs/dynamic/20261126-150305`), and block s206 5 / 5 against 3 / 5 (`outputs/dynamic/20261130-131038`). These were 5 runs per world, do not replay exactly and were measured before the end-margin change; before the dock reserve was added the tree got 12 / 15, and earlier analysis found that the movers-world gain cannot be credited to goal retry.
- The longer emergency-stop zone (`stack_estop_zone.yaml`) does not meet its target: halt clearance 0.248, 0.668, 0.708, 0.391 and 0.090 m in 5 runs, where at
  least 0.10 m is wanted in every run.
- `make check-plugin-swap` fails only on a wrong configuration, mismatched worlds or a plugin that did not load. It reports regressions and the 1.2 time limit but does not fail on them.
  The head-to-head tables also do not count a failed start or an abort against a planner.
- `fast-lio2` was not built (blocked), so `glim` was not run either, although the rule calls for it when every mean ATE is above 0.30 m. rko-lio was accepted as the 3D method without them, so the rule was not carried out in full.
- The reproduction from a clean checkout ran once, on the same machine.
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
