#include "patrol_risk_planner/risk_planner_plugin.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>

#include "nav2_core/planner_exceptions.hpp"
#include "nav2_util/node_utils.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "tf2/utils.h"
#include "tf2_geometry_msgs/tf2_geometry_msgs.hpp"

namespace patrol_risk_planner {

void RiskAwarePlanner::configure(const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name,
                                 std::shared_ptr<tf2_ros::Buffer>, std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) {
  parent_ = parent;
  auto node = parent.lock();
  name_ = name;
  costmap_ros_ = costmap_ros;
  logger_ = node->get_logger();
  clock_ = node->get_clock();
  global_frame_ = costmap_ros->getGlobalFrameID();
  const PlannerParams d = risk_params();
  auto decl = [&](const std::string & key, auto def) { nav2_util::declare_parameter_if_not_declared(node, name + "." + key, rclcpp::ParameterValue(def)); };
  decl("travel_multiplier", d.travel_multiplier);
  decl("clearance_weight", d.clearance_weight);
  decl("clearance_safe_m", d.clearance_safe_m);
  decl("dynamic_weight", d.dynamic_weight);
  decl("dynamic_sigma_m", d.dynamic_sigma_m);
  decl("dynamic_horizon_s", d.dynamic_horizon_s);
  decl("robot_speed", d.robot_speed);
  decl("allow_unknown", false);
  decl("tolerance", 0.25);
  decl("start_snap_m", 0.5);
  decl("smooth_iterations", 200);
  decl("w_smooth", 0.3);
  decl("w_data", 0.2);
  decl("tracked_obstacles_topic", std::string("tracked_obstacles"));
  params_ = d;
  node->get_parameter(name + ".travel_multiplier", params_.travel_multiplier);
  node->get_parameter(name + ".clearance_weight", params_.clearance_weight);
  node->get_parameter(name + ".clearance_safe_m", params_.clearance_safe_m);
  node->get_parameter(name + ".dynamic_weight", params_.dynamic_weight);
  node->get_parameter(name + ".dynamic_sigma_m", params_.dynamic_sigma_m);
  node->get_parameter(name + ".dynamic_horizon_s", params_.dynamic_horizon_s);
  node->get_parameter(name + ".robot_speed", params_.robot_speed);
  node->get_parameter(name + ".allow_unknown", params_.allow_unknown);
  node->get_parameter(name + ".tolerance", tolerance_);
  node->get_parameter(name + ".start_snap_m", start_snap_m_);
  node->get_parameter(name + ".smooth_iterations", smooth_iterations_);
  node->get_parameter(name + ".w_smooth", w_smooth_);
  node->get_parameter(name + ".w_data", w_data_);
  std::string topic;
  node->get_parameter(name + ".tracked_obstacles_topic", topic);
  tracks_sub_ = node->create_subscription<vision_msgs::msg::Detection2DArray>(
    topic, rclcpp::QoS(5), std::bind(&RiskAwarePlanner::on_tracks, this, std::placeholders::_1));
  RCLCPP_INFO(logger_, "%s: risk-aware planner, clearance weight %.2f over %.2f m, moving-obstacle weight %.2f, tracks on '%s'", name_.c_str(),
              params_.clearance_weight, params_.clearance_safe_m, params_.dynamic_weight, topic.c_str());
}

void RiskAwarePlanner::cleanup() { tracks_sub_.reset(); }
void RiskAwarePlanner::activate() {}
void RiskAwarePlanner::deactivate() {}

void RiskAwarePlanner::on_tracks(const vision_msgs::msg::Detection2DArray::SharedPtr msg) {
  const double now = msg->header.stamp.sec + msg->header.stamp.nanosec * 1e-9;
  std::lock_guard<std::mutex> lock(tracks_mutex_);
  for (const auto & det : msg->detections) {
    Track t{now, det.bbox.center.position.x, det.bbox.center.position.y, 0.0, 0.0, 0.5 * std::max(det.bbox.size_x, det.bbox.size_y)};
    auto it = tracks_.find(det.id);
    if (it != tracks_.end()) {
      const double dt = now - it->second.t;
      if (dt > 0.05 && dt < 2.0) {      // finite difference, low-passed
        const double vx = (t.x - it->second.x) / dt, vy = (t.y - it->second.y) / dt;
        t.vx = 0.5 * it->second.vx + 0.5 * vx;
        t.vy = 0.5 * it->second.vy + 0.5 * vy;
      } else if (dt <= 0.05) {
        t.vx = it->second.vx; t.vy = it->second.vy; t.x = it->second.x; t.y = it->second.y;
        t.t = it->second.t;
      }
    }
    tracks_[det.id] = t;
  }
}

std::vector<MovingObstacle> RiskAwarePlanner::current_movers(double now_s) {
  std::vector<MovingObstacle> out;
  std::lock_guard<std::mutex> lock(tracks_mutex_);
  for (auto it = tracks_.begin(); it != tracks_.end();) {
    if (now_s - it->second.t > 1.5) { it = tracks_.erase(it); continue; }          // a track not seen for 1.5 s is dropped
    const double age = now_s - it->second.t;
    out.push_back({it->second.x + it->second.vx * age, it->second.y + it->second.vy * age, it->second.vx, it->second.vy, it->second.radius});
    ++it;
  }
  return out;
}

bool RiskAwarePlanner::nearest_passable(const CostGrid & grid, double wx, double wy, double max_dist_m, double & ox, double & oy) const {
  int cx, cy;
  if (!grid.to_cell(wx, wy, cx, cy)) { return false; }
  const int r = static_cast<int>(std::ceil(max_dist_m / grid.resolution));
  double best = 1e18;
  bool found = false;
  for (int y = cy - r; y <= cy + r; ++y) {
    for (int x = cx - r; x <= cx + r; ++x) {
      if (!grid.inside(x, y)) { continue; }
      const uint8_t c = grid.at(x, y);
      if (!(c < kBlocked || (c == kUnknown && params_.allow_unknown))) { continue; }
      double px, py;
      grid.cell_center(x, y, px, py);
      const double d = std::hypot(px - wx, py - wy);
      if (d <= max_dist_m && d < best) { best = d; ox = px; oy = py; found = true; }      // ties: the first in row-major order, so deterministic
    }
  }
  return found;
}

// the same gradient smoother as Smac's (data pull w_data, neighbour pull w_smooth); a moved point that lands in a blocked cell stays where it was
void RiskAwarePlanner::smooth(const CostGrid & grid, std::vector<std::pair<double, double>> & pts) const {
  if (pts.size() < 3) { return; }
  const auto orig = pts;
  for (int it = 0; it < smooth_iterations_; ++it) {
    double change = 0.0;
    for (size_t i = 1; i + 1 < pts.size(); ++i) {
      const double nx = pts[i].first + w_data_ * (orig[i].first - pts[i].first) + w_smooth_ * (pts[i - 1].first + pts[i + 1].first - 2.0 * pts[i].first);
      const double ny = pts[i].second + w_data_ * (orig[i].second - pts[i].second) + w_smooth_ * (pts[i - 1].second + pts[i + 1].second - 2.0 * pts[i].second);
      int cx, cy;
      if (!grid.to_cell(nx, ny, cx, cy) || grid.at(cx, cy) >= kBlocked) { continue; }
      change += std::abs(nx - pts[i].first) + std::abs(ny - pts[i].second);
      pts[i] = {nx, ny};
    }
    if (change < 1e-6) { break; }
  }
}

nav_msgs::msg::Path RiskAwarePlanner::createPlan(const geometry_msgs::msg::PoseStamped & start, const geometry_msgs::msg::PoseStamped & goal,
                                                 std::function<bool()> cancel_checker) {
  if (start.header.frame_id != global_frame_ || goal.header.frame_id != global_frame_) {
    throw nav2_core::PlannerTFError("start and goal must be in the global frame " + global_frame_);
  }
  CostGrid grid;
  {
    nav2_costmap_2d::Costmap2D * cm = costmap_ros_->getCostmap();
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*(cm->getMutex()));
    grid.width = static_cast<int>(cm->getSizeInCellsX());
    grid.height = static_cast<int>(cm->getSizeInCellsY());
    grid.resolution = cm->getResolution();
    grid.origin_x = cm->getOriginX();
    grid.origin_y = cm->getOriginY();
    grid.cost.assign(cm->getCharMap(), cm->getCharMap() + static_cast<size_t>(grid.width) * grid.height);
  }
  int cx, cy;
  if (!grid.to_cell(start.pose.position.x, start.pose.position.y, cx, cy)) { throw nav2_core::StartOutsideMapBounds("start is outside the costmap"); }
  if (!grid.to_cell(goal.pose.position.x, goal.pose.position.y, cx, cy)) { throw nav2_core::GoalOutsideMapBounds("goal is outside the costmap"); }

  // the robot may stand in the inflated rim next to a wall, and a goal may sit inside it: snap both to the nearest cell the planner can use
  double sx = start.pose.position.x, sy = start.pose.position.y, gx = goal.pose.position.x, gy = goal.pose.position.y;
  if (!nearest_passable(grid, sx, sy, start_snap_m_, sx, sy)) { throw nav2_core::StartOccupied("no free cell within the start snap distance"); }
  if (!nearest_passable(grid, gx, gy, tolerance_, gx, gy)) { throw nav2_core::GoalOccupied("no free cell within the goal tolerance"); }

  if (cancel_checker && cancel_checker()) { throw nav2_core::PlannerTimedOut("cancelled"); }
  const auto movers = current_movers(clock_->now().seconds());
  PlanResult r = plan(grid, sx, sy, gx, gy, params_, movers);
  if (!r.ok) { throw nav2_core::NoValidPathCouldBeFound("risk-aware planner: " + r.reason); }

  std::vector<std::pair<double, double>> pts = r.points;
  smooth(grid, pts);
  nav_msgs::msg::Path path;
  path.header.stamp = clock_->now();
  path.header.frame_id = global_frame_;
  auto pose_at = [&](double x, double y, double yaw) {
    geometry_msgs::msg::PoseStamped p;
    p.header = path.header;
    p.pose.position.x = x;
    p.pose.position.y = y;
    tf2::Quaternion q;
    q.setRPY(0, 0, yaw);
    p.pose.orientation = tf2::toMsg(q);
    return p;
  };
  std::vector<std::pair<double, double>> all;
  all.emplace_back(start.pose.position.x, start.pose.position.y);
  for (const auto & p : pts) { all.push_back(p); }
  all.emplace_back(goal.pose.position.x, goal.pose.position.y);
  for (size_t i = 0; i < all.size(); ++i) {
    if (i + 1 == all.size()) { path.poses.push_back(pose_at(all[i].first, all[i].second, tf2::getYaw(goal.pose.orientation))); continue; }
    path.poses.push_back(pose_at(all[i].first, all[i].second, std::atan2(all[i + 1].second - all[i].second, all[i + 1].first - all[i].first)));
  }
  return path;
}

}  // namespace patrol_risk_planner

PLUGINLIB_EXPORT_CLASS(patrol_risk_planner::RiskAwarePlanner, nav2_core::GlobalPlanner)
