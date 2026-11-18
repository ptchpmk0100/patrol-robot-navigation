# Emergency stop: nav2 baseline

Seed 1, 5 repeats. Obstacle 0.4 x 0.8 m appears 1.0 m ahead of the robot's front at >= 0.5 m/s.

Gate: the robot halts, never touches the obstacle, and has at least 0.1 m of clearance at the first halt. Verdict: **pass** (0 failure(s)).
Target written before the runs (reported, not gated unless --strict): standstill within 0.5 m and 3.0 s; met in 1 of 5 runs.

First halt = speed under 0.05 m/s for 0.2 s (the braking reaction). Standstill = under 0.02 m/s for 1 s (stopped and stays stopped); in between, the planner may re-plan around the obstacle and drive on. Clearance = distance between the robot's footprint and the obstacle, from the ground-truth poses: at the first halt (the braking margin) and the closest approach over the rest of the run (the avoidance manoeuvre; not gated).

| run | speed at trigger m/s | first halt m | first halt s | clearance at halt m | standstill m | standstill s | closest approach m | meets target | hit obstacle |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.509 | 0.852 | 3.476 | 0.293 | 0.855 | 3.5 | 0.077 | no | False |
| 1 | 0.589 | 0.426 | 0.96 | 0.34 | 0.863 | 3.252 | 0.088 | no | False |
| 2 | 0.557 | 0.491 | 1.044 | 0.447 | 17.204 | 32.396 | 0.346 | no | False |
| 3 | 0.581 | 0.414 | 1.2 | 0.388 | 0.417 | 1.236 | 0.074 | yes | False |
| 4 | 0.579 | 0.412 | 0.928 | 0.317 | 1.12 | 6.908 | 0.08 | no | False |
