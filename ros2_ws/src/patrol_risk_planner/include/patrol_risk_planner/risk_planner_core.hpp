// Risk-aware global planner, core (ticket 31). No ROS types: a costmap, a start and a goal in, a path out.
//
// Step cost of the baseline (a Smac-2D-like cost-aware A*):   len * (1 + travel_multiplier * cost / 252)
// Own planner adds, per step, with len the step length in metres:
//   clearance term   clearance_weight * len * ((safe - d) / safe)^2      for d < safe, d = distance to the nearest lethal cell (exact EDT)
//   moving-obstacle  dynamic_weight   * len * sum_i exp(-max(0, |c - p_i(t)| - r_i)^2 / (2 sigma^2))   for t <= horizon,
//                    p_i(t) = position_i + velocity_i * t, t = path length so far / robot speed
// The same weights at zero reproduce the baseline exactly. Deterministic: ties are broken by (f, h, y, x), no hashing, no randomness.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace patrol_risk_planner {

constexpr uint8_t kFree = 0;
constexpr uint8_t kBlocked = 253;   // inscribed cost and above: the robot body cannot be centred here
constexpr uint8_t kLethal = 254;    // an obstacle cell; these are the sources of the clearance distance
constexpr uint8_t kUnknown = 255;

struct CostGrid {
  int width = 0, height = 0;
  double resolution = 0.05;                    // metres per cell
  double origin_x = 0.0, origin_y = 0.0;       // world position of the lower-left corner of cell (0, 0)
  std::vector<uint8_t> cost;                   // row-major, y * width + x, values as in a Nav2 costmap
  uint8_t at(int x, int y) const { return cost[static_cast<size_t>(y) * width + x]; }
  bool inside(int x, int y) const { return x >= 0 && y >= 0 && x < width && y < height; }
  void cell_center(int x, int y, double & wx, double & wy) const {
    wx = origin_x + (x + 0.5) * resolution;
    wy = origin_y + (y + 0.5) * resolution;
  }
  bool to_cell(double wx, double wy, int & x, int & y) const;
};

struct MovingObstacle {
  double x = 0, y = 0;     // position now, world frame
  double vx = 0, vy = 0;   // constant velocity assumed over the horizon
  double radius = 0.3;
};

struct PlannerParams {
  double travel_multiplier = 2.0;     // as Smac's cost_travel_multiplier
  double clearance_weight = 0.0;      // 0 = baseline
  double clearance_safe_m = 1.0;      // no clearance penalty beyond this distance from an obstacle
  double dynamic_weight = 0.0;        // 0 = baseline
  double dynamic_sigma_m = 0.5;
  double dynamic_horizon_s = 15.0;
  double robot_speed = 0.4;           // m/s, converts path length to arrival time
  bool allow_unknown = false;
  long max_expansions = 5000000;
};

struct PlanResult {
  bool ok = false;
  std::string reason;                          // when !ok: "start blocked", "goal blocked", "no path", "start or goal outside the map", "expansion limit"
  std::vector<std::pair<int, int>> cells;      // start to goal inclusive
  std::vector<std::pair<double, double>> points;   // cell centres in the world frame
  double length_m = 0.0;
  double cost = 0.0;
  long expansions = 0;
};

// Baseline parameters: both extra terms off.
inline PlannerParams baseline_params() { return PlannerParams{}; }
// The own planner with its default weights (tuned on the clearance cases of the test library, not on the benchmark).
PlannerParams risk_params();

// Exact Euclidean distance (metres) from every cell to the nearest lethal cell; a large value when there is none.
std::vector<float> clearance_map(const CostGrid & grid);

// A Nav2-style costmap from an occupancy picture: cells marked occupied (true) become lethal, cells within the inscribed radius 253, then
// 252 * exp(-cost_scaling * (d - inscribed)) out to the inflation radius.
CostGrid inflate(const std::vector<bool> & occupied, int width, int height, double resolution, double origin_x, double origin_y,
                 double inscribed_radius, double inflation_radius, double cost_scaling);

PlanResult plan(const CostGrid & grid, double start_x, double start_y, double goal_x, double goal_y, const PlannerParams & params,
                const std::vector<MovingObstacle> & movers = {});

}  // namespace patrol_risk_planner
