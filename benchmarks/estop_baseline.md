# Emergency stop: nav2 baseline

Seed 1, 5 repeats. Obstacle 0.4 x 0.8 m appears 1.0 m ahead of the robot's front at >= 0.5 m/s.

Gate: the robot halts, never touches the obstacle, and has at least 0.1 m of clearance at the first halt. Verdict: **pass** (0 failure(s)).
Target written before the runs (reported, not gated unless --strict): standstill within 0.5 m and 3.0 s; met in 0 of 5 runs.

First halt = speed under 0.05 m/s for 0.2 s (the braking reaction). Standstill = under 0.02 m/s for 1 s (stopped and stays stopped); in between, the planner may re-plan around the obstacle and drive on. Clearance = distance between the robot's footprint and the obstacle, from the ground-truth poses: at the first halt (the braking margin) and the closest approach over the rest of the run (the avoidance manoeuvre; not gated).

| run | speed at trigger m/s | first halt m | first halt s | clearance at halt m | standstill m | standstill s | closest approach m | meets target | hit obstacle |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.576 | 0.281 | 0.64 | 0.518 | 0.711 | 7.316 | 0.058 | no | False |
| 1 | 0.503 | 0.526 | 1.972 | 0.366 | 0.529 | 2.016 | 0.315 | no | False |
| 2 | 0.511 | 0.412 | 0.836 | 0.422 | 20.27 | 37.364 | 0.381 | no | False |
| 3 | 0.557 | 0.616 | 1.652 | 0.249 | 0.647 | 2.796 | 0.099 | no | False |
| 4 | 0.581 | 0.343 | 0.848 | 0.444 | 0.911 | 3.704 | 0.043 | no | False |
