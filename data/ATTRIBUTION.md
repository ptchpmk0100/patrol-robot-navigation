# Data attribution

`intel_raw.carmen` (not versioned; fetch with `make fetch-real-scan`)

- Dataset: Intel Research Lab (Seattle) raw laser and odometry log, CARMEN format.
- Raw log provided by Dirk Hähnel, via Radish: The Robotics Data Set Repository
  (A. Howard and N. Roy, 2003).
- Distributed by the University of Freiburg SLAM evaluation benchmark
  (R. Kümmerle et al., "On measuring the accuracy of SLAM algorithms",
  Autonomous Robots 27(4), 2009):
  http://ais.informatik.uni-freiburg.de/slamevaluation/datasets.php
- License: Creative Commons Attribution License, as stated on that page.
- File: `intel.clf`, 16,433,447 bytes,
  SHA-256 `8db0ad6231b48bad4118e6a2dc78e83213b2c306be3b4ed80a90969891abfe7b`.

Used only for a qualitative map (ticket 18). No real-world pose accuracy is
claimed; the log has no ground truth here.
