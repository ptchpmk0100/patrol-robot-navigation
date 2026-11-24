#include "patrol_risk_planner/risk_planner_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace patrol_risk_planner {

bool CostGrid::to_cell(double wx, double wy, int & x, int & y) const {
  x = static_cast<int>(std::floor((wx - origin_x) / resolution));
  y = static_cast<int>(std::floor((wy - origin_y) / resolution));
  return inside(x, y);
}

PlannerParams risk_params() {
  PlannerParams p;
  p.clearance_weight = 4.0;
  p.clearance_safe_m = 1.0;
  p.dynamic_weight = 6.0;
  return p;
}

namespace {

constexpr double kInf = 1e20;

// one-dimensional squared-distance transform (Felzenszwalb and Huttenlocher), f in squared cells
void edt_1d(const std::vector<double> & f, std::vector<double> & d, std::vector<int> & v, std::vector<double> & z) {
  const int n = static_cast<int>(f.size());
  int k = 0;
  v[0] = 0;
  z[0] = -kInf;
  z[1] = kInf;
  for (int q = 1; q < n; ++q) {
    double s;
    while (true) {
      const int p = v[k];
      s = ((f[q] + static_cast<double>(q) * q) - (f[p] + static_cast<double>(p) * p)) / (2.0 * q - 2.0 * p);
      if (s <= z[k] && k > 0) { --k; } else { break; }
    }
    if (s <= z[k]) { s = z[k] + 1e-9; }
    ++k;
    v[k] = q;
    z[k] = s;
    z[k + 1] = kInf;
  }
  k = 0;
  for (int q = 0; q < n; ++q) {
    while (z[k + 1] < q) { ++k; }
    d[q] = static_cast<double>(q - v[k]) * (q - v[k]) + f[v[k]];
  }
}

}  // namespace

std::vector<float> clearance_map(const CostGrid & grid) {
  const int w = grid.width, h = grid.height;
  std::vector<double> sq(static_cast<size_t>(w) * h, kInf);
  bool any = false;
  for (size_t i = 0; i < sq.size(); ++i) {
    if (grid.cost[i] == kLethal) { sq[i] = 0.0; any = true; }
  }
  std::vector<float> out(sq.size(), 1e6f);
  if (!any) { return out; }
  const int m = std::max(w, h);
  std::vector<double> f(m), d(m), z(m + 1);
  std::vector<int> v(m);
  for (int x = 0; x < w; ++x) {                      // columns
    f.assign(h, 0.0);
    for (int y = 0; y < h; ++y) { f[y] = sq[static_cast<size_t>(y) * w + x]; }
    std::vector<double> dd(h);
    edt_1d(f, dd, v, z);
    for (int y = 0; y < h; ++y) { sq[static_cast<size_t>(y) * w + x] = dd[y]; }
  }
  for (int y = 0; y < h; ++y) {                      // rows
    f.assign(w, 0.0);
    for (int x = 0; x < w; ++x) { f[x] = sq[static_cast<size_t>(y) * w + x]; }
    std::vector<double> dd(w);
    edt_1d(f, dd, v, z);
    for (int x = 0; x < w; ++x) { sq[static_cast<size_t>(y) * w + x] = dd[x]; }
  }
  for (size_t i = 0; i < sq.size(); ++i) { out[i] = static_cast<float>(std::sqrt(sq[i]) * grid.resolution); }
  return out;
}

CostGrid inflate(const std::vector<bool> & occupied, int width, int height, double resolution, double origin_x, double origin_y,
                 double inscribed_radius, double inflation_radius, double cost_scaling) {
  CostGrid g;
  g.width = width; g.height = height; g.resolution = resolution; g.origin_x = origin_x; g.origin_y = origin_y;
  g.cost.assign(static_cast<size_t>(width) * height, kFree);
  for (size_t i = 0; i < occupied.size(); ++i) { if (occupied[i]) { g.cost[i] = kLethal; } }
  const std::vector<float> d = clearance_map(g);
  for (size_t i = 0; i < d.size(); ++i) {
    if (g.cost[i] == kLethal) { continue; }
    if (d[i] <= inscribed_radius) { g.cost[i] = kBlocked; }
    else if (d[i] <= inflation_radius) {
      g.cost[i] = static_cast<uint8_t>(std::min(252.0, 252.0 * std::exp(-cost_scaling * (d[i] - inscribed_radius))));
    }
  }
  return g;
}

PlanResult plan(const CostGrid & grid, double sx, double sy, double gx, double gy, const PlannerParams & p,
                const std::vector<MovingObstacle> & movers) {
  PlanResult res;
  int x0, y0, x1, y1;
  if (!grid.to_cell(sx, sy, x0, y0) || !grid.to_cell(gx, gy, x1, y1)) { res.reason = "start or goal outside the map"; return res; }
  auto passable = [&](int x, int y) {
    const uint8_t c = grid.at(x, y);
    return c < kBlocked || (c == kUnknown && p.allow_unknown);
  };
  if (!passable(x0, y0)) { res.reason = "start blocked"; return res; }
  if (!passable(x1, y1)) { res.reason = "goal blocked"; return res; }

  const int w = grid.width, h = grid.height;
  const size_t n = static_cast<size_t>(w) * h;
  std::vector<float> clear;
  if (p.clearance_weight > 0.0) { clear = clearance_map(grid); }
  const double res_m = grid.resolution;

  // cost of a step that ends in cell (x, y), length len_m, reached after arriving_len_m of path
  auto step_cost = [&](int x, int y, double len_m, double arriving_len_m) {
    const uint8_t c = grid.at(x, y);
    const double cc = (c == kUnknown) ? 252.0 : static_cast<double>(c);
    double s = len_m * (1.0 + p.travel_multiplier * cc / 252.0);
    if (p.clearance_weight > 0.0) {
      const double d = clear[static_cast<size_t>(y) * w + x];
      if (d < p.clearance_safe_m) {
        const double q = (p.clearance_safe_m - d) / p.clearance_safe_m;
        s += p.clearance_weight * len_m * q * q;
      }
    }
    if (p.dynamic_weight > 0.0 && !movers.empty()) {
      const double t = arriving_len_m / std::max(1e-6, p.robot_speed);
      if (t <= p.dynamic_horizon_s) {
        double wx, wy;
        grid.cell_center(x, y, wx, wy);
        double risk = 0.0;
        for (const auto & m : movers) {
          const double px = m.x + m.vx * t, py = m.y + m.vy * t;
          const double gap = std::max(0.0, std::hypot(wx - px, wy - py) - m.radius);
          risk += std::exp(-gap * gap / (2.0 * p.dynamic_sigma_m * p.dynamic_sigma_m));
        }
        s += p.dynamic_weight * len_m * risk;
      }
    }
    return s;
  };

  struct Node { double f, h; int idx; };
  struct Later {
    bool operator()(const Node & a, const Node & b) const {          // true when a comes after b: smaller f, then smaller h, then smaller (y, x)
      if (a.f != b.f) { return a.f > b.f; }
      if (a.h != b.h) { return a.h > b.h; }
      return a.idx > b.idx;
    }
  };
  std::priority_queue<Node, std::vector<Node>, Later> open;
  std::vector<double> g(n, kInf), plen(n, 0.0);
  std::vector<int> parent(n, -1);
  std::vector<char> closed(n, 0);
  auto heuristic = [&](int x, int y) {      // octile distance at the cheapest possible step cost (1 per metre): admissible
    const double dx = std::abs(x - x1), dy = std::abs(y - y1);
    return res_m * ((dx + dy) + (std::sqrt(2.0) - 2.0) * std::min(dx, dy));
  };
  const int s_idx = y0 * w + x0, g_idx = y1 * w + x1;
  g[s_idx] = 0.0;
  open.push({heuristic(x0, y0), heuristic(x0, y0), s_idx});
  static const int dxs[8] = {1, -1, 0, 0, 1, 1, -1, -1};
  static const int dys[8] = {0, 0, 1, -1, 1, -1, 1, -1};
  bool found = false;
  while (!open.empty()) {
    const Node cur = open.top();
    open.pop();
    if (closed[cur.idx]) { continue; }
    closed[cur.idx] = 1;
    if (++res.expansions > p.max_expansions) { res.reason = "expansion limit"; return res; }
    if (cur.idx == g_idx) { found = true; break; }
    const int cx = cur.idx % w, cy = cur.idx / w;
    for (int k = 0; k < 8; ++k) {
      const int nx = cx + dxs[k], ny = cy + dys[k];
      if (!grid.inside(nx, ny) || !passable(nx, ny)) { continue; }
      const bool diag = dxs[k] != 0 && dys[k] != 0;
      if (diag && (!passable(cx + dxs[k], cy) || !passable(cx, cy + dys[k]))) { continue; }     // no corner cutting
      const int nidx = ny * w + nx;
      if (closed[nidx]) { continue; }
      const double len = res_m * (diag ? std::sqrt(2.0) : 1.0);
      const double ng = g[cur.idx] + step_cost(nx, ny, len, plen[cur.idx] + len);
      if (ng < g[nidx]) {
        g[nidx] = ng;
        plen[nidx] = plen[cur.idx] + len;
        parent[nidx] = cur.idx;
        const double hh = heuristic(nx, ny);
        open.push({ng + hh, hh, nidx});
      }
    }
  }
  if (!found) { res.reason = "no path"; return res; }
  for (int i = g_idx; i != -1; i = parent[i]) { res.cells.emplace_back(i % w, i / w); }
  std::reverse(res.cells.begin(), res.cells.end());
  for (const auto & c : res.cells) {
    double wx, wy;
    grid.cell_center(c.first, c.second, wx, wy);
    res.points.emplace_back(wx, wy);
  }
  res.length_m = plen[g_idx];
  res.cost = g[g_idx];
  res.ok = true;
  return res;
}

}  // namespace patrol_risk_planner
