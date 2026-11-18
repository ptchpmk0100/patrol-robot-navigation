# Emergency stop: nav2 baseline

Seed 1, 5 repeats. Obstacle 0.4 x 0.8 m appears 1.0 m ahead of the robot's front at >= 0.5 m/s.
Stated limit (before the runs): standstill within 0.5 m and 3.0 s. Verdict: **fail** (8 failure(s)).

First halt = speed under 0.05 m/s for 0.2 s (the braking reaction). Standstill = under 0.02 m/s for 1 s (stopped and stays stopped); in between, the planner may re-plan around the obstacle and drive on. gap_left = distance from the robot to the obstacle's near face at standstill (negative: the robot is past that line).

| run | speed at trigger m/s | first halt m | first halt s | standstill m | standstill s | gap left m | hit obstacle |
|---|---|---|---|---|---|---|---|
| 0 | 0.507 | 0.686 | 2.776 | 0.689 | 2.804 | 0.307 | False |
| 1 | 0.538 | 0.68 | 1.84 | 0.842 | 7.796 | 0.309 | False |
| 2 | 0.511 | 0.775 | 2.792 | 0.778 | 2.82 | 0.217 | False |
| 3 | 0.581 | 0.413 | 0.976 | 0.929 | 3.62 | 0.176 | False |
| 4 | 0.579 | 0.432 | 0.88 | 0.938 | 3.504 | 0.163 | False |
