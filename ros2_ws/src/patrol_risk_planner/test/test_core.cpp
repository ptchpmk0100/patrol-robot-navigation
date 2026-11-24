// check-planner-core (ticket 31): unit tests of the risk-aware planner core on a library of costmaps, no simulator and no ROS graph.
// Expected values come from the geometry of each map, and path properties are measured here with brute force, never with the planner's own
// distance map. Resolution of every map: 0.1 m per cell. Robot: inscribed radius 0.35 m, inflation 0.8 m, as the Nav2 inflation layer.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "patrol_risk_planner/risk_planner_core.hpp"

using namespace patrol_risk_planner;

namespace {

constexpr double kRes = 0.1;

struct Map {
  std::vector<bool> occupied;     // true = obstacle
  CostGrid grid;                  // inflated costmap
  int w = 0, h = 0;
};

// rows are written top (largest y) to bottom; '#' obstacle, anything else free
Map make_map(const std::vector<std::string> & rows) {
  Map m;
  m.h = static_cast<int>(rows.size());
  m.w = static_cast<int>(rows[0].size());
  m.occupied.assign(static_cast<size_t>(m.w) * m.h, false);
  for (int r = 0; r < m.h; ++r) {
    EXPECT_EQ(static_cast<int>(rows[r].size()), m.w) << "ragged map row " << r;
    for (int x = 0; x < m.w; ++x) { m.occupied[static_cast<size_t>(m.h - 1 - r) * m.w + x] = rows[r][x] == '#'; }
  }
  m.grid = inflate(m.occupied, m.w, m.h, kRes, 0.0, 0.0, 0.35, 0.8, 3.0);
  return m;
}

// a room w x h cells with a one-cell wall all round
std::vector<std::string> room(int w, int h) {
  std::vector<std::string> r(h, "#" + std::string(w - 2, '.') + "#");
  r.front() = std::string(w, '#');
  r.back() = std::string(w, '#');
  return r;
}
void block(std::vector<std::string> & rows, int x0, int x1, int row0, int row1) {     // fill columns x0..x1 and rows row0..row1 (top-based) with '#'
  for (int r = row0; r <= row1; ++r) { for (int x = x0; x <= x1; ++x) { rows[r][x] = '#'; } }
}

double brute_clearance_cell(const Map & m, int cx, int cy) {
  double best = 1e9;
  for (int y = 0; y < m.h; ++y) {
    for (int x = 0; x < m.w; ++x) {
      if (m.occupied[static_cast<size_t>(y) * m.w + x]) { best = std::min(best, std::hypot(x - cx, y - cy) * kRes); }
    }
  }
  return best;
}
double path_clearance(const Map & m, const PlanResult & r) {
  double best = 1e9;
  for (const auto & c : r.cells) { best = std::min(best, brute_clearance_cell(m, c.first, c.second)); }
  return best;
}

// the path is a valid answer: starts and ends in the requested cells, steps are 8-neighbour moves, every cell is passable, no diagonal
// squeezes between two blocked cells, and the stated length is the sum of the steps
void expect_valid(const Map & m, const PlanResult & r, double sx, double sy, double gx, double gy) {
  ASSERT_TRUE(r.ok) << r.reason;
  ASSERT_FALSE(r.cells.empty());
  int x0, y0, x1, y1;
  ASSERT_TRUE(m.grid.to_cell(sx, sy, x0, y0));
  ASSERT_TRUE(m.grid.to_cell(gx, gy, x1, y1));
  EXPECT_EQ(r.cells.front(), std::make_pair(x0, y0));
  EXPECT_EQ(r.cells.back(), std::make_pair(x1, y1));
  double len = 0;
  for (size_t i = 0; i < r.cells.size(); ++i) {
    const auto c = r.cells[i];
    EXPECT_LT(m.grid.at(c.first, c.second), kBlocked) << "path enters a blocked cell at step " << i;
    EXPECT_FALSE(m.occupied[static_cast<size_t>(c.second) * m.w + c.first]) << "path enters an obstacle at step " << i;
    if (i == 0) { continue; }
    const auto p = r.cells[i - 1];
    const int dx = c.first - p.first, dy = c.second - p.second;
    EXPECT_TRUE(std::abs(dx) <= 1 && std::abs(dy) <= 1 && (dx != 0 || dy != 0)) << "step " << i << " is not a neighbour move";
    if (dx != 0 && dy != 0) {
      EXPECT_LT(m.grid.at(p.first + dx, p.second), kBlocked) << "corner cut at step " << i;
      EXPECT_LT(m.grid.at(p.first, p.second + dy), kBlocked) << "corner cut at step " << i;
    }
    len += kRes * ((dx != 0 && dy != 0) ? std::sqrt(2.0) : 1.0);
  }
  EXPECT_NEAR(len, r.length_m, 1e-9);
  EXPECT_EQ(r.points.size(), r.cells.size());
}

}  // namespace

TEST(Distance, ClearanceMapMatchesBruteForceOnARandomMap) {
  std::mt19937 rng(7);
  std::vector<std::string> rows(23, std::string(31, '.'));
  for (auto & row : rows) { for (auto & ch : row) { if (rng() % 9 == 0) { ch = '#'; } } }
  const Map m = make_map(rows);
  const std::vector<float> d = clearance_map(m.grid);
  for (int y = 0; y < m.h; ++y) {
    for (int x = 0; x < m.w; ++x) { EXPECT_NEAR(d[static_cast<size_t>(y) * m.w + x], brute_clearance_cell(m, x, y), 1e-4) << x << "," << y; }
  }
}

TEST(Distance, NoObstacleMeansFarAway) {
  const Map m = make_map(std::vector<std::string>(10, std::string(10, '.')));
  EXPECT_GT(clearance_map(m.grid)[0], 1000.0f);
}

TEST(Inflation, CostsFallWithDistanceAndTheBodyRadiusIsBlocked) {
  std::vector<std::string> rows(21, std::string(41, '.'));
  rows[10][20] = '#';
  const Map m = make_map(rows);
  EXPECT_EQ(m.grid.at(20, 10), kLethal);
  EXPECT_EQ(m.grid.at(20 + 3, 10), kBlocked);          // 0.3 m <= 0.35 m inscribed radius
  EXPECT_LT(m.grid.at(20 + 6, 10), kBlocked);          // 0.6 m
  EXPECT_GT(m.grid.at(20 + 6, 10), m.grid.at(20 + 7, 10));
  EXPECT_EQ(m.grid.at(20 + 12, 10), kFree);            // beyond 0.8 m
}

TEST(Basic, EmptyRoomGivesTheOctileShortestPathForBothPlanners) {
  const Map m = make_map(room(60, 40));
  for (const PlannerParams & p : {baseline_params(), risk_params()}) {
    const PlanResult r = plan(m.grid, 1.0, 1.0, 5.0, 3.0, p);
    expect_valid(m, r, 1.0, 1.0, 5.0, 3.0);
    // 40 cells in x, 20 in y: 20 diagonal + 20 straight steps, but the walls' inflation pushes the path off the wall, so it is at least that long
    EXPECT_GE(r.length_m, 0.1 * (20 * std::sqrt(2.0) + 20) - 1e-9);
    EXPECT_LE(r.length_m, 0.1 * (20 * std::sqrt(2.0) + 20) + 0.5);
  }
}

TEST(Basic, ZeroWeightsReproduceTheBaselineExactly) {
  const Map m = make_map(room(60, 40));
  PlannerParams zero = risk_params();
  zero.clearance_weight = 0.0;
  zero.dynamic_weight = 0.0;
  const std::vector<MovingObstacle> mover = {{3.0, 2.0, 0.0, 0.1, 0.3}};
  EXPECT_EQ(plan(m.grid, 1.0, 1.0, 5.0, 3.0, zero, mover).cells, plan(m.grid, 1.0, 1.0, 5.0, 3.0, baseline_params()).cells);
}

TEST(Refusals, StartInsideAnObstacleGoalInsideAnObstacleAndOutsideTheMapAreRefusedWithAReason) {
  std::vector<std::string> rows = room(60, 40);
  block(rows, 28, 31, 10, 30);
  const Map m = make_map(rows);
  EXPECT_EQ(plan(m.grid, 1.0, 2.0, 3.0, 2.0, risk_params()).reason, "goal blocked");
  EXPECT_EQ(plan(m.grid, 1.0, 2.0, 3.0, 2.0, risk_params()).ok, false);
  EXPECT_EQ(plan(m.grid, 3.0, 2.0, 1.0, 2.0, baseline_params()).reason, "start blocked");
  EXPECT_EQ(plan(m.grid, 1.0, 1.0, 50.0, 1.0, baseline_params()).reason, "start or goal outside the map");
}

TEST(Refusals, AWallAcrossTheWholeRoomMeansNoPath) {
  std::vector<std::string> rows = room(60, 40);
  block(rows, 29, 30, 0, 39);
  const Map m = make_map(rows);
  const PlanResult r = plan(m.grid, 1.0, 2.0, 5.0, 2.0, risk_params());
  EXPECT_FALSE(r.ok);
  EXPECT_EQ(r.reason, "no path");
  EXPECT_TRUE(r.cells.empty());
}

TEST(Refusals, UnknownCellsAreAWallUnlessAllowed) {
  Map m = make_map(room(60, 40));
  for (int y = 0; y < m.h; ++y) { for (int x = 29; x <= 30; ++x) { if (m.grid.at(x, y) != kLethal) { m.grid.cost[static_cast<size_t>(y) * m.w + x] = kUnknown; } } }
  EXPECT_FALSE(plan(m.grid, 1.0, 2.0, 5.0, 2.0, baseline_params()).ok);
  PlannerParams p = baseline_params();
  p.allow_unknown = true;
  EXPECT_TRUE(plan(m.grid, 1.0, 2.0, 5.0, 2.0, p).ok);
}

TEST(Basic, ADiagonalStepBetweenTwoBlockedCellsIsNotAllowed) {
  CostGrid g;
  g.width = 4; g.height = 4; g.resolution = 1.0;
  g.cost.assign(16, kFree);
  g.cost[2 * 4 + 1] = kBlocked;      // (x 1, y 2)
  g.cost[1 * 4 + 2] = kBlocked;      // (x 2, y 1)
  const PlanResult r = plan(g, 1.5, 1.5, 2.5, 2.5, baseline_params());
  ASSERT_TRUE(r.ok) << r.reason;
  EXPECT_GE(r.length_m, 5.0) << "a squeeze through the corner (length 1.41) is not a legal move";
}

TEST(Determinism, SameInputGivesTheSamePathEveryTime) {
  std::vector<std::string> rows = room(80, 50);
  block(rows, 20, 22, 5, 30);
  block(rows, 45, 47, 20, 44);
  const std::vector<MovingObstacle> movers = {{4.0, 2.5, 0.0, 0.2, 0.3}};
  const Map a = make_map(rows), b = make_map(rows);
  const PlanResult r1 = plan(a.grid, 1.0, 1.0, 7.0, 4.0, risk_params(), movers);
  const PlanResult r2 = plan(a.grid, 1.0, 1.0, 7.0, 4.0, risk_params(), movers);
  const PlanResult r3 = plan(b.grid, 1.0, 1.0, 7.0, 4.0, risk_params(), movers);
  ASSERT_TRUE(r1.ok);
  EXPECT_EQ(r1.cells, r2.cells);
  EXPECT_EQ(r1.cells, r3.cells);
  EXPECT_EQ(r1.cost, r3.cost);          // bit-identical, not just close
  EXPECT_EQ(r1.expansions, r3.expansions);
}

// ---- clearance cases: the own planner never has less clearance than the baseline, and has more where the baseline cuts close ----

struct ClearanceCase { std::string name; std::vector<std::string> rows; double sx, sy, gx, gy; bool must_improve; };

std::vector<ClearanceCase> clearance_cases() {
  std::vector<ClearanceCase> cases;
  {   // a corridor 1.6 m wide with a right-angle turn: the baseline cuts the inner corner
    std::vector<std::string> r(60, std::string(60, '#'));
    for (int row = 0; row < 60; ++row) { for (int x = 0; x < 60; ++x) { const bool horiz = row >= 4 && row < 20 && x >= 4 && x < 56; const bool vert = x >= 40 && x < 56 && row >= 4 && row < 56; if (horiz || vert) { r[row][x] = '.'; } } }
    cases.push_back({"corridor with a corner", r, 1.2, 4.75, 4.75, 1.2, false});     // the baseline already stays mid-corridor here: a regression guard, no improvement expected
  }
  {   // a wall with a narrow gap (1.1 m) on the straight line and a wide gap (2.2 m) just below it
    std::vector<std::string> r = room(80, 70);
    block(r, 39, 40, 1, 68);
    for (int row = 30; row <= 40; ++row) { r[row][39] = r[row][40] = '.'; }        // narrow gap: rows 30..40, y = 2.9 .. 3.9
    for (int row = 44; row <= 66; ++row) { r[row][39] = r[row][40] = '.'; }        // wide gap: rows 44..66, y = 0.3 .. 2.5, a 0.3 m bar between the two gaps
    cases.push_back({"narrow gap on the line, wide gap nearby", r, 1.0, 3.4, 7.0, 3.4, true});
  }
  {   // an open room with a pillar next to the straight line
    std::vector<std::string> r = room(80, 50);
    block(r, 38, 41, 22, 27);
    cases.push_back({"pillar beside the line", r, 1.0, 3.0, 7.0, 2.4, true});
  }
  {   // an open room, nothing near the line: both planners may agree
    cases.push_back({"open room", room(80, 50), 1.0, 1.5, 7.0, 3.5, false});
  }
  {   // a door only 1.0 m wide that must be used: nothing to improve, the own planner must still get through and not lose clearance
    std::vector<std::string> r = room(80, 50);
    block(r, 39, 40, 1, 48);
    for (int row = 22; row <= 31; ++row) { r[row][39] = r[row][40] = '.'; }
    cases.push_back({"the only door is narrow", r, 1.0, 2.6, 7.0, 2.6, false});
  }
  return cases;
}

TEST(ClearanceCases, OwnPlannerNeverHasLessClearanceThanTheBaselineAndImprovesWhereTheBaselineCutsClose) {
  for (const auto & c : clearance_cases()) {
    SCOPED_TRACE(c.name);
    const Map m = make_map(c.rows);
    const PlanResult base = plan(m.grid, c.sx, c.sy, c.gx, c.gy, baseline_params());
    const PlanResult own = plan(m.grid, c.sx, c.sy, c.gx, c.gy, risk_params());
    expect_valid(m, base, c.sx, c.sy, c.gx, c.gy);
    expect_valid(m, own, c.sx, c.sy, c.gx, c.gy);
    const double cb = path_clearance(m, base), co = path_clearance(m, own);
    std::printf("[ case ] %-40s clearance baseline %.2f m, own %.2f m; length baseline %.2f m, own %.2f m\n", c.name.c_str(), cb, co,
                base.length_m, own.length_m);
    EXPECT_GE(co, cb - 1e-9) << "own planner has less clearance than the baseline";
    if (c.must_improve) { EXPECT_GE(co, cb + 0.05) << "expected at least 5 cm more clearance where the baseline cuts close"; }
    EXPECT_LE(own.length_m, 1.6 * base.length_m) << "the detour for clearance must stay bounded";
  }
}

// ---- moving obstacles ----

// smallest distance, over the path, between the robot at time (path length so far / speed) and the mover's predicted position, less its radius
double predicted_gap(const Map &, const PlanResult & r, const MovingObstacle & mo, double speed) {
  double best = 1e9, len = 0;
  for (size_t i = 0; i < r.points.size(); ++i) {
    if (i > 0) { len += std::hypot(r.points[i].first - r.points[i - 1].first, r.points[i].second - r.points[i - 1].second); }
    const double t = len / speed;
    best = std::min(best, std::hypot(r.points[i].first - (mo.x + mo.vx * t), r.points[i].second - (mo.y + mo.vy * t)) - mo.radius);
  }
  return best;
}

TEST(MovingObstacles, OwnPlannerRoutesAroundWhereAWalkerWillBeAndTheBaselineDoesNot) {
  const Map m = make_map(room(100, 100));
  // robot from the left to the right along y = 3; a walker starts above the line and walks down across it at 0.5 m/s and is on the line after 10 s, when the robot (0.4 m/s) is at the middle
  const MovingObstacle walker{5.0, 8.0, 0.0, -0.5, 0.4};
  const PlannerParams own_p = risk_params();
  const PlanResult base = plan(m.grid, 1.0, 3.0, 9.0, 3.0, baseline_params(), {walker});
  const PlanResult own = plan(m.grid, 1.0, 3.0, 9.0, 3.0, own_p, {walker});
  expect_valid(m, base, 1.0, 3.0, 9.0, 3.0);
  expect_valid(m, own, 1.0, 3.0, 9.0, 3.0);
  const double gb = predicted_gap(m, base, walker, own_p.robot_speed), go = predicted_gap(m, own, walker, own_p.robot_speed);
  std::printf("[ walker ] predicted gap baseline %.2f m, own %.2f m; length baseline %.2f, own %.2f\n", gb, go, base.length_m, own.length_m);
  EXPECT_LT(gb, 0.3) << "the case is only meaningful if the baseline's path meets the walker";
  EXPECT_GE(go, gb + 0.5);
  EXPECT_GE(go, 0.5);
  EXPECT_LE(own.length_m, 1.5 * base.length_m);
}

TEST(MovingObstacles, AWalkerFarFromTheRouteChangesNothing) {
  const Map m = make_map(room(100, 60));
  const MovingObstacle far_away{5.0, 5.7, 0.0, 0.5, 0.3};
  EXPECT_EQ(plan(m.grid, 1.0, 1.5, 9.0, 1.5, risk_params(), {far_away}).cells, plan(m.grid, 1.0, 1.5, 9.0, 1.5, risk_params()).cells);
}

TEST(MovingObstacles, AWalkerBlockingTheOnlyDoorStillLeavesAValidPath) {
  std::vector<std::string> rows = room(80, 50);
  block(rows, 39, 40, 1, 48);
  for (int row = 22; row <= 31; ++row) { rows[row][39] = rows[row][40] = '.'; }
  const Map m = make_map(rows);
  const MovingObstacle walker{4.0, 2.6, 0.2, 0.0, 0.3};          // walks through the door ahead of the robot
  const PlanResult r = plan(m.grid, 1.0, 2.6, 7.0, 2.6, risk_params(), {walker});
  expect_valid(m, r, 1.0, 2.6, 7.0, 2.6);                         // risk is a cost, never a wall: the plan exists and the controller decides
}
