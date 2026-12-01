> Archived earlier project: this document covers only the MuJoCo warehouse robot, not the current patrol robot. See the [current project](../README.md).

# Methods, evaluation protocol and results

This document describes how the system works and how every reported number was
produced. All results are **simulation results** (MuJoCo 3D physics) except the
qualitative real-laser replay, which uses a public dataset.

## 1. System overview

```
 wheel encoders ─┐                    ┌─> occupancy grid (log-odds, ray casting)
 gyro (z) ───────┼─> pose estimate ───┤
 2D LiDAR ───────┘   (odometry + ICP  ├─> footprint-aware A* global planner
 station beacons      scan matching)  │     (layered costmap, risk cost)
                                      └─> rollout (DWA-style) local controller
                                                │
                       order state machine <────┘  dock · pick · secure · deliver · unload · return
                                                │
                     wheel commands + station actions  ──>  replayable trace
                                                │
              independent evaluator: fresh MuJoCo replay of the trace
              (parcel position, contacts every physics substep, true clearance)
```

The navigator receives only **sensor frames** (wheel deltas, gyro rate, LiDAR
ranges, short-range station beacon IDs, dock contact, deck load) and public order
data. It never reads simulator pose, obstacle geometry, scenario schedules or
parcel truth. A mission emits a trace of wheel commands and station actions with
no ground truth in it; the evaluator rebuilds the world from the seed and replays
the commands in fresh physics. A mission's own status text can never pass a check.

## 2. Simulation

- **Engine:** MuJoCo, CPU only for every benchmark (`CUDA_VISIBLE_DEVICES=-1`),
  500 Hz physics, 100 Hz arm/conveyor control, 10 Hz navigation ticks (sensing
  and wheel commands).
- **Robot:** differential-drive AMR with velocity-controlled wheels, a deck with
  a physical clamp, 128-ray planar LiDAR (10 m) at 0.55 m, noisy encoders and gyro.
- **Workcell:** a fixed loading arm (inverse kinematics, scripted pick/place,
  grasp as a runtime weld only after an observed physical precondition), a deck
  clamp with real mass transfer, and receiving conveyors with a shuttle. A parcel
  is delivered only when its body physically rests on the assigned conveyor.
- **Scenarios (fixed warehouse):** nominal order, other bays, crossing traffic,
  late physical aisle blockage, unreachable bay, wheel slip, sensor dropout,
  unsafe localization, failed docking, lost load, wrong bay, loop and aliasing.
- **Generated warehouses:** a versioned generator builds deterministic worlds
  from three topology families (parallel aisles, cross-aisles, asymmetric rack
  islands) with randomized racks, aisle widths and low pallet hazards. An
  independent configuration-space validator (rasterized AMR footprint) admits a
  world only if depot, pickup and every evaluated bay are connected.

## 3. Estimation and mapping

- **EKF baseline (small rover):** wheel-odometry prediction fused with gyro and
  known-marker range/bearing updates (Joseph-form covariance update), evaluated
  for accuracy (RMSE against MuJoCo pose) and consistency (final-pose NEES
  inside the 99% chi-square band, plus an over-confident negative control that
  must fail that band).
- **Occupancy grid:** log-odds inverse sensor model with ray casting; a separate
  saturated-evidence view feeds the global planner.
- **Scan matching:** bounded nearest-neighbour ICP between nearby scans with
  gyro-propagated yaw; corrections are gated against dead reckoning so repeated
  shelving cannot alias. Short-range station beacons anchor the estimate near
  docks; a verified depot revisit closes the loop.

## 4. Planning and control

- **Global planner:** 8-connected A* on a costmap inflated by the robot
  footprint. The *baseline* policy minimizes path length with a hard inflation
  equal to its controller's safety gate. The *risk-aware* policy adds a soft
  obstacle-clearance cost scaled by pose uncertainty.
- **Local controller:** a dynamic-window-style rollout over a fixed lattice of
  wheel-speed commands (forward arcs, reverse arcs, in-place turns), each
  simulated 0.8 s ahead against the live LiDAR points. Three safety rules came
  out of failure analysis:
  1. *escape instead of trap* - inside the safety margin, only moves that never
     get closer and end farther away are accepted;
  2. *corner-sweep gate* - in-place turns are allowed only when the chassis
     corners (0.43 m radius) clear every return;
  3. *speed matched to traction* - the top speed keeps the measured stopping
     distance of the low-traction chassis inside the margin.
- **Moving obstacles (fixed warehouse):** a footprint corridor stops the robot
  for anything ahead of the chassis, a wider corridor slows it, and LiDAR returns
  landing in confidently free map cells are treated as moving traffic to yield to.
- **Recovery:** bounded stop, re-sense and replan, then a physically verified
  safe stop. Failures are typed exceptions (no route, stalled, timeout, transfer,
  localization divergence) so every failed case is classified.

## 5. Evaluation protocol

- **Safety evidence:** prohibited contacts (AMR or carried parcel against racks,
  walls, pallets, conveyors, traffic) are counted at **every 2 ms physics
  substep**; clearance is the exact surface distance between the AMR collision
  geometry and the obstacles (`mj_geomDistance`), never a proxy.
- **Paired benchmark:** both policies run the same world, order, sensors,
  estimator, footprint and recovery; per world and order the runner records
  success, contacts, clearance, time, path length, map coverage and map IoU, and
  replays every trace in fresh physics.
- **Development vs held-out:** the archived protocol says limits were frozen
  before tuning. Eight development worlds were used for calibration. Twenty
  further worlds were sealed, with only a SHA-256 seed commitment stored before
  they were executed **exactly once** after the navigation stack was frozen.
  The committed held-out evidence was produced in the earlier private repository
  and cites commits that are absent from this history. Its provenance cannot be
  checked here, and held-out verification fails in this repository.
- **Statistics:** medians over successful pairs, a required minimum share of
  pairs where both policies succeed (so a broken baseline cannot inflate the
  comparison), bootstrap 95% intervals, and a named failure taxonomy.
- **Resources:** at most four isolated single-thread workers on CPU cores 8-11,
  4 GiB memory cap, no GPU, no network port.

## 6. Results

### Held-out generated warehouses (20 worlds x 2 orders x 2 policies, run once)

These are archived results from the earlier private repository. The files are
committed here, but this repository does not contain the commits they cite, so
the run's provenance cannot be checked from this history.

| metric | baseline | risk-aware | requirement |
|---|---|---|---|
| delivered and returned (fresh replay) | 33/40 | **40/40** | risk >= 90% |
| prohibited contacts | 0 | **0** | 0 |
| median minimum true clearance (paired) | 0.15 m | **0.24 m** | gain >= 0.05 m |
| median paired clearance gain | | **+0.098 m** | |
| median time / path ratio (risk / baseline) | | 1.03 / 1.04 | <= 1.5 / 1.4 |
| map coverage, median / 10th pct | | 0.74 / 0.53 | >= 0.55 / 0.45 |
| map IoU, median / 10th pct | | 0.48 / 0.44 | >= 0.40 / 0.30 |
| runtime of the 80-mission matrix | | 357 s | <= 600 s |

Baseline failures: 6 timeouts, 1 no-route, no collisions. The report's bootstrap
intervals are for means; a post-hoc median bootstrap gives a clearance-gain
interval of 0.052-0.110 m. Raw evidence: `outputs/generated_benchmark/heldout/`.

### EKF sensor fusion (small rover, 50 seeds x 60 s, 10 s marker blackout)

| | wheel odometry | EKF |
|---|:---:|:---:|
| median XY path RMSE vs MuJoCo pose | 0.306 m | **0.019 m** |
| mean final-pose NEES (99% band 2.18-3.97) | | **3.32** |
| over-confident negative control (100x less noise) | | 332, rejected |

### Development worlds (8 worlds x 2 orders x 2 policies)

Risk 16/16 delivered, 0 contacts, paired 13/16, clearance gain 0.091 m, time
ratio 1.01, path ratio 1.04, map IoU 0.46. Evidence:
`outputs/generated_benchmark/development/`.

### Failure analysis that changed the controller

On the first fresh development run the baseline stalled on 15 of 16 orders.
Tracing every command's source in fresh replays found three real safety bugs
shared by both policies (unchecked in-place turns sweeping chassis corners into
racks; a gate that rejected even moves away from an obstacle once inside the
margin; a speed lattice whose stopping distance exceeded the margin on the
low-traction chassis). Fixing them took the baseline from 1/16 to 13/16 with zero
collisions for either policy. A collision-counting bug was also found and fixed:
contacts had been sampled once per five physics substeps, undercounting by about
five times; a reference test now compares against an independent per-substep count.

### Real 2D laser data (qualitative)

The public Intel Research Lab (Seattle) CARMEN log (13,631 scans) is replayed
through the project's occupancy-grid code. Raw odometry smears the roughly
30 m lab across a 66 m x 56 m arc; SE(2) scan-to-submap ICP seeded by odometry (13,629 of 13,630 scan
pairs accepted) recovers the lab's loop corridor and rooms. Without loop closure,
revisited walls show some doubling. No real-world accuracy is claimed.

## 7. Limitations

- Simulation only; no real robot. The real-laser replay is qualitative.
- Generated warehouses use primitive rack blocks; the detailed shelving, traffic
  and workcell faults live in the fixed warehouse scenarios.
- Generated missions use a wide scan-match gate (2 m), so aliasing protection is
  effectively off there; the fixed-warehouse missions keep the 0.18 m gate.
- The paired-success share on held-out (33/40 = 0.83) clears its 0.80 floor by
  a small margin, and the clearance-gain interval lower bound (0.052 m) is close
  to its 0.05 m limit.
- In the crossing-traffic scenario, a vehicle starting about 1 m from the AMR
  makes the mission end with a blocked-route error rather than a clean safe stop.
- The real-laser map has no loop closure.

## 8. Data attribution

Intel Research Lab raw log provided by Dirk Hähnel via Radish (A. Howard and
N. Roy, 2003), distributed by the University of Freiburg SLAM benchmark
(R. Kümmerle et al., *On measuring the accuracy of SLAM algorithms*,
Autonomous Robots 27(4), 2009) under the Creative Commons Attribution License.
See `data/ATTRIBUTION.md`; the log itself is fetched, hash-checked, not versioned.
