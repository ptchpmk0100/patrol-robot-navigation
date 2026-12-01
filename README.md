# Patrol robot navigation

A simulated patrol robot on **ROS 2 Jazzy, Gazebo Harmonic and Nav2**. It maps a generated indoor floor with a 16-beam 3D LiDAR, localizes on the saved map, visits an ordered list of checkpoints, returns to its dock, and is scored by an evaluator that reads only a simulator ground-truth record. Own methods (a risk-aware planner plugin, a Voronoi patrol planner, a patrol behaviour tree, a watchdog) are measured against the Nav2 baseline on generated worlds, and negative results are kept in the tables. Phase 3 adds a hand-built outdoor campus with simulated GNSS, GPS-waypoint routes and a ramp; two of its checks fail (see below).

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

## Outdoor campus (phase 3)

A hand-built 70 x 50 m campus with made-up coordinates: buildings, paved paths, a 1:12 ramp, lawns and a pond as keep-out zones. Wheel odometry, IMU and a simulated GNSS receiver (1 m horizontal noise, no fixes inside marked zones near buildings) are fused by two `robot_localization` EKFs and `navsat_transform`. Nav2 drives routes given as latitude and longitude. The campus robot differs from the indoor one: a GNSS receiver, and its chassis mass placed 0.10 m further forward so that the tail does not hit the ramp.

Measured on 2026-12-01 at `9d4ba54`; limits were approved before the first accuracy run.

| check | result |
|---|---|
| `check-gnss`: error against ground truth on one fixed route | pass. Outside dropout zones 95th percentile 0.59 m and maximum 0.85 m (limits 1.5 and 3 m); inside 0.23 m (limit 4 m); back within 1.5 m after each zone. All 5 scored runs of the day passed (4 of them before two paths were widened; one is quoted) |
| `check-ramps`: cross the ramp 5 times, never mark it as an obstacle | pass. 19 of 20 crossings since the chassis mass change passed; one earlier crossing marked a single cell, cause unknown |
| `check-campus`: ramp drive and a wall that must be hit | pass |
| `check-campus-route`: 3 GPS routes, no keep-out entry, collision or missed entrance | **fail**: the south route was aborted; the other two passed |
| `check-campus-benchmark`: 4 variants x 3 routes x 2 repeats | **fail**: 23 of 24 runs ok, 1 hang (parked cars, north route). Combined from a run cut off after 21 and a rerun of one variant |

Variants: unchanged, parked cars, crossing pedestrians, extra GNSS dropout zones. Cars and pedestrians are not in the navigation map. An earlier run had 18 of 24 ok; since then the global costmap was given the laser scan, the chassis mass moved and two paths were widened, so the effect of each is not separated.

## Known gaps

- Campus: position error of about 0.7 to 1 m can put the estimate against a building, and the planner then refuses to start ("Start occupied") and the goal is aborted. This is within the GNSS limits above. It failed the south route and earlier benchmark runs. The one hang in the final benchmark is different ("no valid path found") and its cause is not known.
- Campus: part of the robot was off the paving in 33 percent (north), 11 percent (south) and 2 percent (west) of samples of the three routes. This is reported, not a pass rule.
- Campus: both filters are given the start pose, and heading rests on the gyro from there. The routes never come near a keep-out zone; the evidence for the keep-out filter is a planned path across the pond. Obstacles lower than about 0.26 m can be read as ground by the ramp-safe scan. Pedestrians are boxes moved by the test harness.
- Campus: the planned comparison of AMCL with a 3D prior-map localizer on the ramp was dropped.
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
make check-campus check-gnss check-campus-route check-ramps   # outdoor campus
make check-campus-benchmark     # 24 campus runs, about 40 minutes
```

Third-party reference pictures are described, not committed.
