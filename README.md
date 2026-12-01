# Patrol robot navigation

[![unit tests](https://github.com/ptchpmk0100/patrol-robot-navigation/actions/workflows/tests.yml/badge.svg)](https://github.com/ptchpmk0100/patrol-robot-navigation/actions/workflows/tests.yml)

A simulated patrol robot built on **ROS 2 Jazzy, Gazebo Harmonic and Nav2**, with an independent evaluator that scores patrol runs from the simulator's own record, not from what the robot reports about itself.

https://github.com/user-attachments/assets/2db58fcd-565b-483a-b167-fc72118cc99a

*One recorded indoor patrol: three checkpoints and back to the dock, with the LiDAR scan, planned path and driven trail drawn over the scene. This run localized on the generator's true map and passed the evaluator with 0 collisions, a 173.7 s mission and 0.44 m minimum clearance (commit `de6b88b`; behaviour tree, risk-aware planner configuration and watchdog on). The factory scene is for the demo only and is not one of the benchmark worlds. The file is also in the repository: [media/patrol_demo_v4.mp4](media/patrol_demo_v4.mp4).*

<sub>Scene models from [Gazebo Fuel](https://fuel.gazebosim.org) (OpenRobotics): Pallet_Rack, Forklift, Packing_Station, Pallet_Jack and Pallet_Standard by Cole Biesemeyer, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), placed and scaled, meshes unmodified; further CC0 models in [assets/ATTRIBUTION.md](assets/ATTRIBUTION.md).</sub>

## What it does

- **Indoors:** patrols generated floors, visiting an ordered list of checkpoints and returning to its dock. SLAM mapping with a 16-beam 3D LiDAR and localization on the built map are checked on their own.
- **Own methods, measured against the Nav2 baseline:** a risk-aware global planner plugin (C++), a Voronoi patrol planner, a patrol behaviour tree, and a safety watchdog.
- **Outdoors:** on a hand-built campus, fuses wheel odometry, IMU and simulated GNSS, follows routes given as latitude and longitude, and crosses a ramp.
- **Evaluation:** a recorder that listens only to the simulator, benchmark worlds generated from seeds, and a sealed benchmark run once on a frozen stack.

## Results at a glance

All simulated, on one 12-core laptop. Failures are listed with the passes.

Benchmark patrols and the demo video localize on the generator's true map. SLAM mapping (driven on that true map) and localization on the SLAM-built map are checked separately.

| What was measured | Result |
|---|---|
| Sealed benchmark, 10 unseen worlds x 5 repeats: Nav2 baseline | 47 / 50 runs passed, 0 collisions |
| Same, risk-aware planner plugin | 47 / 50, 0 collisions, same median mission time within 1 percent |
| Same, Voronoi patrol | 49 / 50, but slower and with **less** clearance: it misses its own goal |
| 3D odometry bake-off (mean trajectory error) | rko-lio 0.386 m, kiss-icp 0.430 m, kiss-slam 0.441 m |
| Campus GNSS fusion, one fixed route | 95th-percentile error 0.59 m outside dropout zones, 0.23 m maximum inside them |
| Campus ramp, 5 crossings | passes: the ramp is never marked as an obstacle |
| Campus GPS routes, 3 routes | **fails**: 1 of 3 aborted |
| Campus benchmark with parked cars, pedestrians and GNSS dropout | **fails**: 23 / 24 runs ok (combined from two runs) |
| Recovery after the robot is teleported ("kidnapped") | **fails**: 8 of 9 events recovered in one run, 9 of 10 in another |

The main known limits: kidnap recovery is not reliable; the Voronoi patrol passes closer to obstacles than waypoint following; the longer emergency-stop zone misses its clearance target in some runs; and on the campus, a position error under 1 m beside a wall can make the planner refuse to start. Full tables, conditions and the complete list: **[docs/RESULTS.md](docs/RESULTS.md)**.

## Architecture (indoor stack)

```mermaid
flowchart LR
    G["World generator<br>seeded SDF, rooms and doors"] --> SIM["Gazebo Harmonic<br>diff-drive robot, 3D LiDAR, IMU"]
    SIM --> REC["Ground-truth recorder<br>Gazebo transport only"]
    SIM --> PERC["Scan from the 3D cloud<br>EKF wheel + IMU"]
    PERC --> LOC["AMCL on the generator's true map"]
    LMON["Localization monitor + recovery<br>(optional; off in benchmarks)"] -.-> LOC
    LOC --> PLAN["Global planner<br>Smac 2D or risk-aware plugin"]
    PLAN --> CTRL["Rotation shim + regulated pure pursuit"]
    MAP["Voronoi graph of the map<br>(offline legs)"] -.-> PLAN
    BT["Patrol behaviour tree<br>go, inspect, retry, skip with reason, dock<br>(optional; off in benchmarks)"] --> PLAN
    CTRL --> SAFE["Collision monitor + velocity smoother"]
    SAFE -.-> WATCH["Safety watchdog<br>(optional; off in benchmarks)"]
    WATCH --> SIM
    SAFE --> SIM
    REC --> EVAL["Independent evaluator<br>visits, collisions, clearance, idleness"]
```

The navigation stack has no write access to the run record; a status message from the stack never passes a check.

The campus stack replaces localization with two `robot_localization` filters and `navsat_transform`, and adds a ramp-safe projection of the 3D cloud.

## Quick start

Developed on Ubuntu 24.04. There is no install script, and this has not been tried on a second machine.

```bash
sudo apt install ros-jazzy-desktop ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-ros-gz \
  ros-jazzy-robot-localization ros-jazzy-slam-toolbox ros-jazzy-pointcloud-to-laserscan \
  ros-jazzy-behaviortree-cpp ros-jazzy-vision-msgs ros-jazzy-geographic-msgs
# plus uv: https://docs.astral.sh/uv/

make setup test            # Python environment and unit tests (no simulator needed)
make check-patrol-fixed    # one indoor patrol, headless
make check-campus          # drive over the campus ramp, headless
```

Run the `check-*` targets from a shell where the project's virtual environment is **not** activated. The simulator targets build the ROS workspace first.

| Area | Targets |
|---|---|
| Indoor benchmarks | `check-benchmark-dev` (20 worlds x 5 repeats, about 2 hours) |
| Methods | `check-planner-core`, `check-voronoi`, `check-plugin-swap`, `check-controllers`, `check-bakeoff` |
| Behaviour and safety | `check-bt`, `check-safety`, `check-kidnap` |
| Campus | `check-campus`, `check-gnss`, `check-campus-route`, `check-ramps`, `check-campus-benchmark` (about 40 minutes) |

## Repository layout

| Path | Contents |
|---|---|
| `ros2_ws/src/` | ROS 2 packages: simulation and launch files, risk-aware planner, behaviour tree |
| `src/` | Python modules: world generators, evaluator, campaigns, GNSS logic |
| `tools/` | One script per check |
| `tests/` | Unit tests |
| `benchmarks/`, `acceptance/` | Committed baselines and decisions |
| `docs/` | [Results and known gaps](docs/RESULTS.md), and the earlier warehouse project ([docs/WAREHOUSE.md](docs/WAREHOUSE.md), MuJoCo, own mapping and planning) |

Third-party reference pictures are described, not committed.

## Licence

The project's own code is [MIT licensed](LICENSE). Third-party material keeps its own terms: Gazebo Fuel models seen in the demo video (see [assets/ATTRIBUTION.md](assets/ATTRIBUTION.md)) and the Intel Research Lab laser log behind the real-scan images (see [data/ATTRIBUTION.md](data/ATTRIBUTION.md)).
