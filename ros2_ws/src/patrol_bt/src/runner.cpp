// patrol_bt_runner: the ROS 2 side of the patrol tree (ticket 35). Navigator = Nav2's NavigateToPose action plus the two costmap-clearing services.
// Parameters: ids, xs, ys, inspect_s, optional (parallel arrays for the checkpoints), dock_x, dock_y, attempts, goal_timeout_s, time_limit_s, log_path.
// Runs on simulated time; writes the patrol log JSON to log_path when the tree ends (and every few seconds while it runs), then exits 0.
#include <chrono>
#include <fstream>

#include "geometry_msgs/msg/pose_stamped.hpp"
#include "nav2_msgs/action/navigate_to_pose.hpp"
#include "patrol_bt/patrol_tree.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "nav2_msgs/srv/clear_entire_costmap.hpp"
#include <thread>

using namespace std::chrono_literals;
using NavigateToPose = nav2_msgs::action::NavigateToPose;

class Nav2Navigator : public patrol_bt::Navigator {
public:
  explicit Nav2Navigator(rclcpp::Node::SharedPtr node) : node_(node) {
    client_ = rclcpp_action::create_client<NavigateToPose>(node_, "navigate_to_pose");
    clear_global_ = node_->create_client<nav2_msgs::srv::ClearEntireCostmap>("/global_costmap/clear_entirely_global_costmap");
    clear_local_ = node_->create_client<nav2_msgs::srv::ClearEntireCostmap>("/local_costmap/clear_entirely_local_costmap");
  }
  void start_goto(double x, double y) override {
    status_ = patrol_bt::GoalStatus::kRunning;
    handle_.reset();
    NavigateToPose::Goal goal;
    goal.pose.header.frame_id = "map";
    goal.pose.header.stamp = node_->now();
    goal.pose.pose.position.x = x;
    goal.pose.pose.position.y = y;
    goal.pose.pose.orientation.w = 1.0;
    rclcpp_action::Client<NavigateToPose>::SendGoalOptions opt;
    ++serial_;
    const int mine = serial_;
    opt.goal_response_callback = [this, mine](const rclcpp_action::ClientGoalHandle<NavigateToPose>::SharedPtr & h) {
      if (mine != serial_) { return; }
      if (!h) { status_ = patrol_bt::GoalStatus::kFailed; } else { handle_ = h; }
    };
    opt.result_callback = [this, mine](const rclcpp_action::ClientGoalHandle<NavigateToPose>::WrappedResult & r) {
      if (mine != serial_) { return; }
      status_ = r.code == rclcpp_action::ResultCode::SUCCEEDED ? patrol_bt::GoalStatus::kSucceeded : patrol_bt::GoalStatus::kFailed;
    };
    client_->async_send_goal(goal, opt);
  }
  patrol_bt::GoalStatus poll() override { return status_; }
  void cancel() override {
    ++serial_;                                   // late callbacks of the old goal are ignored
    if (handle_) { client_->async_cancel_goal(handle_); handle_.reset(); }
    status_ = patrol_bt::GoalStatus::kFailed;
  }
  void recover() override {
    auto req = std::make_shared<nav2_msgs::srv::ClearEntireCostmap::Request>();
    if (clear_global_->service_is_ready()) { clear_global_->async_send_request(req); }
    if (clear_local_->service_is_ready()) { clear_local_->async_send_request(req); }
  }
  double now_s() const override { return node_->now().seconds(); }
private:
  rclcpp::Node::SharedPtr node_;
  rclcpp_action::Client<NavigateToPose>::SharedPtr client_;
  rclcpp::Client<nav2_msgs::srv::ClearEntireCostmap>::SharedPtr clear_global_, clear_local_;
  rclcpp_action::ClientGoalHandle<NavigateToPose>::SharedPtr handle_;
  patrol_bt::GoalStatus status_ = patrol_bt::GoalStatus::kRunning;
  int serial_ = 0;
};

int main(int argc, char ** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<rclcpp::Node>("patrol_bt_runner");
  auto ids = node->declare_parameter<std::vector<std::string>>("ids", std::vector<std::string>{});
  auto xs = node->declare_parameter<std::vector<double>>("xs", std::vector<double>{});
  auto ys = node->declare_parameter<std::vector<double>>("ys", std::vector<double>{});
  auto insp = node->declare_parameter<std::vector<double>>("inspect_s", std::vector<double>{});
  auto opt = node->declare_parameter<std::vector<bool>>("optional", std::vector<bool>{});
  const double dock_x = node->declare_parameter<double>("dock_x", 0.0), dock_y = node->declare_parameter<double>("dock_y", 0.0);
  patrol_bt::Settings s;
  s.attempts = static_cast<int>(node->declare_parameter<int>("attempts", 3));
  s.goal_timeout_s = node->declare_parameter<double>("goal_timeout_s", 150.0);
  s.time_limit_s = node->declare_parameter<double>("time_limit_s", 600.0);
  const std::string log_path = node->declare_parameter<std::string>("log_path", "bt_log.json");
  std::vector<patrol_bt::Checkpoint> cps;
  for (size_t i = 0; i < ids.size(); ++i) {
    cps.push_back({ids[i], xs.at(i), ys.at(i), i < insp.size() ? insp[i] : 0.0, i < opt.size() ? static_cast<bool>(opt[i]) : false});
  }
  auto nav = std::make_shared<Nav2Navigator>(node);
  while (rclcpp::ok() && node->now().seconds() <= 0.0) { rclcpp::spin_some(node); std::this_thread::sleep_for(20ms); }
  patrol_bt::PatrolTree tree(cps, {"dock", dock_x, dock_y, 0.0, false}, s, nav);
  auto write = [&]() { std::ofstream f(log_path + ".tmp"); f << tree.log().to_json() << "\n"; f.close(); std::rename((log_path + ".tmp").c_str(), log_path.c_str()); };
  double last_write = 0;
  while (rclcpp::ok()) {
    rclcpp::spin_some(node);
    if (tree.tick()) { break; }
    if (nav->now_s() - last_write > 5.0) { write(); last_write = nav->now_s(); }
    std::this_thread::sleep_for(50ms);
  }
  write();
  rclcpp::shutdown();
  return 0;
}
