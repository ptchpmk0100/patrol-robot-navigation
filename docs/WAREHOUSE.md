> Archived earlier project: this document describes a MuJoCo warehouse robot, not the current patrol robot. See the [current project](../README.md).

<div align="center">

# 🏭 Warehouse AMR: sensor fusion, navigation and a physics-verified benchmark

**An autonomous mobile robot maps an unknown warehouse from LiDAR, loads a parcel with a robot arm, avoids traffic and
blockages, delivers to the right conveyor and drives home. Every result is scored by an independent physics replay.**

[![tests](https://github.com/ptchpmk0100/patrol-robot-navigation/actions/workflows/tests.yml/badge.svg)](https://github.com/ptchpmk0100/patrol-robot-navigation/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![mujoco](https://img.shields.io/badge/simulator-MuJoCo-orange)
![cpu](https://img.shields.io/badge/benchmarks-CPU%20only-555)
![benchmark](https://img.shields.io/badge/held--out-sealed%2C%20run%20once-2a78d6)

[![Final demo: pickup, crossing traffic, conveyor delivery, return](media/final_demo.gif)](media/final_demo.mp4)

<sub>One continuous run in MuJoCo: arm pickup, loaded AMR yields to a crossing vehicle, conveyor transfer at bay A,
return to the depot. Overview camera, robot-follow camera, the robot's own LiDAR map and route, and the order timeline.
<a href="media/final_demo.mp4">MP4</a></sub>

| **40 / 40** | **0** | **+0.098 m** | **1.03×** |
|:---:|:---:|:---:|:---:|
| parcels delivered and returned on 20 unseen generated warehouses (risk-aware policy) | collisions, counted at every 2 ms physics step | median extra clearance over the shortest-path baseline | median time cost of that extra safety |

</div>

## What it does

- **Perceives only through sensors.** Wheel encoders, a gyro, a 128-ray 2D LiDAR and short-range station beacons. The
  navigator never sees simulator pose, obstacle geometry or the parcel's true position.
- **Maps and localizes.** Log-odds occupancy grid mapping, odometry fused with ICP scan matching, beacon anchoring and
  loop closure at a verified depot revisit (an EKF with consistency testing in the original rover stage).
- **Plans and controls.** Footprint-aware A* on an inflated costmap, a risk-aware cost that buys clearance in proportion
  to pose uncertainty, and a dynamic-window-style rollout controller with collision-safe escape behaviour.
- **Handles a real job.** A fixed robot arm picks the parcel onto the AMR's deck, a clamp secures it with real mass, and
  delivery counts only when the parcel physically rests on the assigned receiving conveyor.
- **Fails safely.** Late aisle blockages, crossing traffic, wheel slip, sensor dropout, failed docking, lost load and
  wrong bay all end in a replan or a physically verified safe stop, never in a false "delivered".
- **Proves it.** Missions emit only wheel commands and station actions. A separate evaluator rebuilds the world and
  replays them in fresh physics. A sealed held-out benchmark was executed exactly once on a frozen navigation stack.

## Demos

| Generated warehouse (risk-aware policy) | Late aisle blockage: detect and replan |
|:---:|:---:|
| ![generated warehouse](media/generated_risk.gif) | ![blockage and replan](media/blockage_replan.gif) |
| Deterministically generated cross-aisle layout; the robot maps it from LiDAR while delivering | A pallet drops into the aisle after pickup; the robot replans on its live map |

| Robotic load transfer | Conveyor delivery at bay A |
|:---:|:---:|
| ![pickup](media/final_pickup.png) | ![unload](media/final_unload.png) |

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="media/heldout_clearance_dark.png">
  <img alt="Held-out benchmark: per-order closest approach to obstacles, baseline vs risk-aware" src="media/heldout_clearance_light.png">
</picture>

**Sealed held-out benchmark:** 20 unseen generated warehouses × 2 orders × 2 policies, 80 missions and 80 fresh physics
replays, executed once in 357 s on four CPU cores. The navigation stack and every limit were recorded as frozen beforehand.
The committed evidence was produced in the earlier private repository and cites commits that are absent from this history.
Its provenance cannot be checked here, and the held-out verification fails in this repository.

| metric | shortest-path baseline | risk-aware | limit |
|---|:---:|:---:|:---:|
| delivered and returned (fresh replay) | 33 / 40 | **40 / 40** | ≥ 90 % |
| prohibited contacts | 0 | **0** | 0 |
| median closest approach (paired) | 0.15 m | **0.24 m** | gain ≥ 0.05 m |
| median time / path ratio | | 1.03 / 1.04 | ≤ 1.5 / 1.4 |
| map IoU, median / 10th percentile | | 0.48 / 0.44 | ≥ 0.40 / 0.30 |

**Sensor-fusion baseline (EKF):** over 50 seeded 60 s runs with a 10 s marker blackout, the EKF (wheel odometry + gyro
+ landmark range/bearing) reaches a median path RMSE of **0.019 m** against 0.306 m for wheel odometry alone, about
**16× lower**. It is also consistent: mean final-pose NEES is 3.32, inside the 99 % chi-square band [2.18, 3.97], while a
filter declaring 100× too little noise scores 332 and is correctly rejected.

**Real laser data:** the public Intel Research Lab log (13,631 scans) replayed through the same mapping code.

| raw odometry | odometry + SE(2) scan-to-submap ICP |
|:---:|:---:|
| <img src="media/real_scan_intel_odometry.png" width="380" alt="raw odometry map"> | <img src="media/real_scan_intel.png" width="300" alt="scan-matched map"> |

Full protocol, numbers, the failure analysis that reshaped the controller, and limitations:
**[METHODS.md](METHODS.md)**.

## How it works

```mermaid
flowchart LR
    S["🛰️ Sensors<br>encoders · gyro · 2D LiDAR · beacons"] --> E["📍 Localization<br>odometry + ICP scan matching<br>beacon anchors · loop closure"]
    S --> M["🗺️ Occupancy grid<br>log-odds ray casting"]
    E --> M
    M --> P["🧭 Global planner<br>footprint-aware A*<br>risk-weighted costmap"]
    P --> C["🎮 Local controller<br>rollout over wheel-command lattice<br>escape + corner-sweep safety"]
    C --> O["📦 Order state machine<br>dock · pick · secure · deliver · unload · return"]
    O --> T["🧾 Trace<br>wheel commands + station actions only"]
    T --> V["⚖️ Independent evaluator<br>fresh MuJoCo replay · contacts every substep<br>true clearance · parcel on conveyor"]
```

## Engineering highlights

- **Independent verification:** status messages can never pass a check. Forged "DELIVERED" traces, premature transfer
  commands and stale evidence are all rejected by acceptance tests.
- **Archived benchmark protocol:** development and sealed held-out splits, a SHA-256 manifest commitment recorded before
  the run, paired statistics, bootstrap confidence intervals, a minimum paired-success rule and a named failure taxonomy
  (no route, stalled, timeout, transfer, localization divergence). The frozen-stack record cannot be validated here.
- **Safety engineering from failure analysis:** command-source tracing in replays exposed corner-sweep collisions, a
  controller trap inside the safety margin, momentum on a low-traction chassis, and a contact counter that sampled once
  per five physics steps. Each fix landed with a regression test.
- **Reproducible and isolated:** pinned environment (`uv.lock`), hash-pinned public data and GitHub Actions CI. `make test`
  runs 445 tests. `make check-regressions` prints 28 rows: the unit tests plus 27 acceptance gates. Benchmarks are capped
  to four CPU cores and 4 GiB through `systemd-run`, `taskset` and cgroups with no GPU.

## Quick start

```bash
make setup                 # Python 3.12 environment from uv.lock
make test                  # 445 tests, including the current patrol project
make benchmark             # EKF vs odometry, 50 seeded runs
make fetch-real-scan
make real-scan-replay      # real-laser maps in outputs/

# GPU-rendered videos (EGL) into outputs/
make industrial-preview
make generated-preview SEED=9011 FAMILY=cross ORDER=bay_a POLICY=risk
make courier-preview
make check-demo-preview    # requires courier-preview first
make industrial-final-demo

# Development benchmark and regression checks
make industrial-development-v2
make check-industrial-development-v2
make check-regressions     # 28 rows, about 8.5 minutes
```

Linux, Python 3.12 and [uv](https://docs.astral.sh/uv/). Benchmarks need a user systemd session (`tools/run_isolated.sh`).
Videos need ffmpeg and EGL. The development benchmark command overwrites `outputs/generated_benchmark/development/`.

## Repository layout

```
src/mobile_fusion/              rover EKF, mapping and scan matching, real-laser replay (radish.py)
src/mobile_fusion/industrial/   warehouse world, workcell, missions, planner, controller,
                                world generator, benchmark runners, video renderer
acceptance/                     independent physical acceptance checks and frozen limits
tests/                          unit tests
tools/                          isolation wrapper, regression runner, data fetch, README media
outputs/generated_benchmark/    committed benchmark evidence (JSON, CSV, Markdown, plots)
docs/                           METHODS.md and README media
```

## Skills and technologies

**Robotics:** autonomous mobile robot (AMR), warehouse automation and intralogistics, sensor fusion, state estimation,
extended Kalman filter (EKF), NEES consistency testing, 2D LiDAR, occupancy grid mapping, ICP scan matching, SLAM
building blocks (scan-to-submap matching, loop closure), localization, path planning, A* search, costmap inflation,
risk-aware planning, dynamic window approach (DWA) style local control, collision avoidance, moving-obstacle yielding,
recovery behaviours, pick-and-place, inverse kinematics, docking, mission state machines.

**Simulation and evaluation:** MuJoCo physics simulation, procedural world generation, configuration-space feasibility
validation, sealed held-out benchmarks, paired A/B comparison, bootstrap confidence intervals, failure taxonomy,
replay-based verification, real-dataset replay (CARMEN logs).

**Software:** Python 3.12, NumPy, Pillow, FFmpeg, pytest, test-driven development, uv, Make, GitHub Actions CI, Linux,
systemd, cgroups, reproducible and resource-isolated pipelines.

## Limitations

Simulation only, with no real robot; the real-laser map is qualitative and has no loop closure. Generated warehouses
use primitive rack shapes. Generated missions use a wide scan-match gate, so aliasing protection is effectively off
there. The held-out paired-success rate (0.83) and the clearance-gain interval (0.052–0.110 m) clear their limits by small
margins. Details are in [METHODS.md](METHODS.md#7-limitations).

## Data attribution

Intel Research Lab raw laser log provided by Dirk Hähnel via Radish (A. Howard and N. Roy), distributed by the
University of Freiburg SLAM benchmark (Kümmerle et al., 2009) under the Creative Commons Attribution License. See
[data/ATTRIBUTION.md](../data/ATTRIBUTION.md).
