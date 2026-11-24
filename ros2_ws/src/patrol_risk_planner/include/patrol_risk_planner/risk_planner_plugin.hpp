// Nav2 global planner plugin around the risk-aware planner core (ticket 32). Swapped with SmacPlanner2D by configuration only:
//   planner_server.GridBased.plugin: "patrol_risk_planner::RiskAwarePlanner"
#pragma once
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "nav2_core/global_planner.hpp"
#include "nav2_costmap_2d/costmap_2d_ros.hpp"
#include "patrol_risk_planner/risk_planner_core.hpp"
#include "vision_msgs/msg/detection2_d_array.hpp"

namespace patrol_risk_planner {

class RiskAwarePlanner : public nav2_core::GlobalPlanner {
public:
  void configure(const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, std::string name, std::shared_ptr<tf2_ros::Buffer> tf,
                 std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros) override;
  void cleanup() override;
  void activate() override;
  void deactivate() override;
  nav_msgs::msg::Path createPlan(const geometry_msgs::msg::PoseStamped & start, const geometry_msgs::msg::PoseStamped & goal,
                                 std::function<bool()> cancel_checker) override;

private:
  struct Track { double t, x, y, vx, vy, radius; };
  void on_tracks(const vision_msgs::msg::Detection2DArray::SharedPtr msg);
  std::vector<MovingObstacle> current_movers(double now_s);
  bool nearest_passable(const CostGrid & grid, double wx, double wy, double max_dist_m, double & ox, double & oy) const;
  void smooth(const CostGrid & grid, std::vector<std::pair<double, double>> & pts) const;

  rclcpp_lifecycle::LifecycleNode::WeakPtr parent_;
  rclcpp::Logger logger_{rclcpp::get_logger("risk_aware_planner")};
  rclcpp::Clock::SharedPtr clock_;
  std::string name_, global_frame_;
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  PlannerParams params_;
  double tolerance_ = 0.25, start_snap_m_ = 0.5, w_smooth_ = 0.3, w_data_ = 0.2;
  int smooth_iterations_ = 200;
  rclcpp::Subscription<vision_msgs::msg::Detection2DArray>::SharedPtr tracks_sub_;
  std::mutex tracks_mutex_;
  std::map<std::string, Track> tracks_;
};

}  // namespace patrol_risk_planner
