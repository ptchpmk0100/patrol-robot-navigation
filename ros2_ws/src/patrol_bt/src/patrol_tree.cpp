#include "patrol_bt/patrol_tree.hpp"

#include <sstream>

#include "behaviortree_cpp/bt_factory.h"

namespace patrol_bt {

namespace {

std::string esc(const std::string & s) {
  std::string o;
  for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; } o += c; }
  return o;
}
void write_cp(std::ostringstream & o, const CheckpointLog & c) {
  o << "{\"id\":\"" << esc(c.id) << "\",\"status\":\"" << c.status << "\",\"reason\":\"" << esc(c.reason) << "\",\"attempts\":" << c.attempts
    << ",\"t_first_goal_s\":" << c.t_first_goal_s << ",\"t_done_s\":" << c.t_done_s << "}";
}

// everything the nodes share
struct Context {
  std::vector<Checkpoint> cps;
  Checkpoint dock;
  Settings settings;
  std::shared_ptr<Navigator> nav;
  PatrolLog log;
  std::map<int, std::string> last_failure;
  double last_hold_end_s = -1e9;
  double t0 = 0;
  CheckpointLog & entry(int i) { return i < 0 ? log.dock : log.checkpoints[static_cast<size_t>(i)]; }
  const Checkpoint & target(int i) const { return i < 0 ? dock : cps[static_cast<size_t>(i)]; }
  // why stop number i may not be pursued any more, or nullptr. The dock (i < 0) has until the end margin; a checkpoint stops when the dock reserve begins.
  const char * spent(int i) const {
    const double t = nav->now_s() - t0;
    const double end_s = settings.time_limit_s - settings.end_margin_s;
    if (t > end_s) { return "time_limit"; }
    return i >= 0 && t > end_s - settings.dock_reserve_s ? "dock_reserve" : nullptr;
  }
};

class Recover : public BT::StatefulActionNode {
public:
  Recover(const std::string & n, const BT::NodeConfig & c, Context * ctx) : BT::StatefulActionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {BT::InputPort<int>("cp")}; }
  BT::NodeStatus onStart() override {
    if (ctx_->spent(getInput<int>("cp").value())) { return BT::NodeStatus::SUCCESS; }     // GoTo gives up at once: nothing to recover for
    ctx_->nav->recover();
    started_ = ctx_->nav->now_s();
    return ctx_->settings.retry_wait_s <= 0 ? BT::NodeStatus::SUCCESS : BT::NodeStatus::RUNNING;
  }
  BT::NodeStatus onRunning() override {
    return ctx_->nav->now_s() - started_ >= ctx_->settings.retry_wait_s ? BT::NodeStatus::SUCCESS : BT::NodeStatus::RUNNING;
  }
  void onHalted() override {}
private:
  Context * ctx_;
  double started_ = 0;
};

class GoTo : public BT::StatefulActionNode {
public:
  GoTo(const std::string & n, const BT::NodeConfig & c, Context * ctx) : BT::StatefulActionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {BT::InputPort<int>("cp")}; }
  BT::NodeStatus onStart() override {
    cp_ = getInput<int>("cp").value();
    if (const char * why = ctx_->spent(cp_)) { ctx_->last_failure[cp_] = why; return BT::NodeStatus::FAILURE; }
    free_retries_ = 0;
    waiting_ = !ctx_->nav->ready();
    hold_since_ = ctx_->nav->now_s();
    if (!waiting_) { send(); }
    return BT::NodeStatus::RUNNING;
  }
  BT::NodeStatus onRunning() override {
    if (const char * why = ctx_->spent(cp_)) { ctx_->nav->cancel(); ctx_->last_failure[cp_] = why; return BT::NodeStatus::FAILURE; }
    if (waiting_) {
      if (ctx_->nav->ready()) { waiting_ = false; ctx_->last_hold_end_s = ctx_->nav->now_s(); send(); return BT::NodeStatus::RUNNING; }
      if (ctx_->nav->now_s() - hold_since_ > ctx_->settings.max_hold_s) { ctx_->last_failure[cp_] = "hold_timeout"; return BT::NodeStatus::FAILURE; }
      return BT::NodeStatus::RUNNING;
    }
    if (!ctx_->nav->ready()) {                                   // held from outside: stop the goal, do not use up the attempt
      ctx_->nav->cancel();
      --ctx_->entry(cp_).attempts;
      waiting_ = true;
      hold_since_ = ctx_->nav->now_s();
      return BT::NodeStatus::RUNNING;
    }
    const GoalStatus s = ctx_->nav->poll();
    if (s == GoalStatus::kSucceeded) { return BT::NodeStatus::SUCCESS; }
    if (s == GoalStatus::kFailed) {
      if (ctx_->nav->now_s() - ctx_->last_hold_end_s < ctx_->settings.hold_grace_s && free_retries_ < 3) {      // still settling after a hold: send again, free
        ++free_retries_;
        --ctx_->entry(cp_).attempts;
        send();
        return BT::NodeStatus::RUNNING;
      }
      ctx_->last_failure[cp_] = "navigation_failed";
      return BT::NodeStatus::FAILURE;
    }
    if (ctx_->nav->now_s() - started_ > ctx_->settings.goal_timeout_s) {
      ctx_->nav->cancel();
      ctx_->last_failure[cp_] = "goal_timeout";
      return BT::NodeStatus::FAILURE;
    }
    return BT::NodeStatus::RUNNING;
  }
  void onHalted() override { ctx_->nav->cancel(); }
private:
  void send() {
    CheckpointLog & e = ctx_->entry(cp_);
    ++e.attempts;
    if (e.t_first_goal_s < 0) { e.t_first_goal_s = ctx_->nav->now_s() - ctx_->t0; }
    started_ = ctx_->nav->now_s();
    ctx_->nav->start_goto(ctx_->target(cp_).x, ctx_->target(cp_).y);
  }
  Context * ctx_;
  double started_ = 0, hold_since_ = 0;
  bool waiting_ = false;
  int free_retries_ = 0;
  int cp_ = 0;
};

class Inspect : public BT::StatefulActionNode {
public:
  Inspect(const std::string & n, const BT::NodeConfig & c, Context * ctx) : BT::StatefulActionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {BT::InputPort<int>("cp")}; }
  BT::NodeStatus onStart() override {
    cp_ = getInput<int>("cp").value();
    started_ = ctx_->nav->now_s();
    return wait_s() <= 0 ? done() : BT::NodeStatus::RUNNING;
  }
  BT::NodeStatus onRunning() override {
    return ctx_->nav->now_s() - started_ >= wait_s() ? done() : BT::NodeStatus::RUNNING;
  }
  void onHalted() override {}
private:
  double wait_s() const { const double i = ctx_->target(cp_).inspect_s; return i > 0 ? i + ctx_->settings.inspect_margin_s : 0.0; }
  BT::NodeStatus done() {
    CheckpointLog & e = ctx_->entry(cp_);
    e.status = "visited";
    e.t_done_s = ctx_->nav->now_s() - ctx_->t0;
    return BT::NodeStatus::SUCCESS;
  }
  Context * ctx_;
  double started_ = 0;
  int cp_ = 0;
};

class Skip : public BT::SyncActionNode {
public:
  Skip(const std::string & n, const BT::NodeConfig & c, Context * ctx) : BT::SyncActionNode(n, c), ctx_(ctx) {}
  static BT::PortsList providedPorts() { return {BT::InputPort<int>("cp")}; }
  BT::NodeStatus tick() override {
    const int cp = getInput<int>("cp").value();
    CheckpointLog & e = ctx_->entry(cp);
    const std::string why = ctx_->last_failure.count(cp) ? ctx_->last_failure[cp] : "not_attempted";
    e.status = "skipped";
    e.reason = why == "time_limit" || why == "dock_reserve" ? why : why + "_after_" + std::to_string(e.attempts) + "_attempts";
    e.t_done_s = ctx_->nav->now_s() - ctx_->t0;
    return BT::NodeStatus::SUCCESS;                // a skip is a handled outcome: the patrol goes on
  }
private:
  Context * ctx_;
};

std::string leg(int cp, int attempts) {
  const std::string c = std::to_string(cp);
  return "<Fallback>"
         "<Sequence><RetryUntilSuccessful num_attempts=\"" + std::to_string(attempts) + "\"><Sequence><Recover cp=\"" + c + "\"/><GoTo cp=\"" + c + "\"/></Sequence></RetryUntilSuccessful>"
         "<Inspect cp=\"" + c + "\"/></Sequence>"
         "<Skip cp=\"" + c + "\"/></Fallback>";
}

}  // namespace

struct PatrolTree::Impl {
  Context ctx;
  BT::BehaviorTreeFactory factory;
  BT::Tree tree;
  bool started = false;
};

PatrolTree::PatrolTree(std::vector<Checkpoint> checkpoints, Checkpoint dock, Settings settings, std::shared_ptr<Navigator> nav)
: impl_(new Impl) {
  Context & c = impl_->ctx;
  c.cps = std::move(checkpoints);
  c.dock = std::move(dock);
  c.settings = settings;
  c.nav = std::move(nav);
  for (const auto & cp : c.cps) { CheckpointLog l; l.id = cp.id; c.log.checkpoints.push_back(l); }
  c.log.dock.id = c.dock.id.empty() ? "dock" : c.dock.id;
  Context * raw = &c;
  impl_->factory.registerBuilder<Recover>("Recover", [raw](const std::string & n, const BT::NodeConfig & cfg) { return std::make_unique<Recover>(n, cfg, raw); });
  impl_->factory.registerBuilder<GoTo>("GoTo", [raw](const std::string & n, const BT::NodeConfig & cfg) { return std::make_unique<GoTo>(n, cfg, raw); });
  impl_->factory.registerBuilder<Inspect>("Inspect", [raw](const std::string & n, const BT::NodeConfig & cfg) { return std::make_unique<Inspect>(n, cfg, raw); });
  impl_->factory.registerBuilder<Skip>("Skip", [raw](const std::string & n, const BT::NodeConfig & cfg) { return std::make_unique<Skip>(n, cfg, raw); });
  std::string body;
  for (size_t i = 0; i < c.cps.size(); ++i) { body += leg(static_cast<int>(i), c.settings.attempts); }
  body += leg(-1, c.settings.attempts);          // the dock is the last stop; a failed dock is recorded as skipped with its reason
  const std::string xml = "<root BTCPP_format=\"4\"><BehaviorTree ID=\"Patrol\"><Sequence>" + body + "</Sequence></BehaviorTree></root>";
  impl_->tree = impl_->factory.createTreeFromText(xml);
}

PatrolTree::~PatrolTree() = default;

bool PatrolTree::tick() {
  if (!impl_->started) { impl_->ctx.t0 = impl_->ctx.nav->now_s(); impl_->started = true; }
  if (impl_->ctx.nav->abort_requested()) {
    Context & c = impl_->ctx;
    c.nav->cancel();
    const double t = c.nav->now_s() - c.t0;
    for (int i = -1; i < static_cast<int>(c.cps.size()); ++i) {
      CheckpointLog & e = c.entry(i);
      if (e.status == "pending") { e.status = "skipped"; e.reason = "safety_stop"; e.t_done_s = t; }
    }
    c.log.finished = true;
    return true;
  }
  const BT::NodeStatus s = impl_->tree.tickOnce();
  if (s != BT::NodeStatus::RUNNING) { impl_->ctx.log.finished = true; return true; }
  return false;
}

const PatrolLog & PatrolTree::log() const { return impl_->ctx.log; }

std::string PatrolLog::to_json() const {
  std::ostringstream o;
  o.precision(6);
  o << "{\"finished\":" << (finished ? "true" : "false") << ",\"checkpoints\":[";
  for (size_t i = 0; i < checkpoints.size(); ++i) { if (i) { o << ","; } write_cp(o, checkpoints[i]); }
  o << "],\"dock\":";
  write_cp(o, dock);
  o << "}";
  return o.str();
}

}  // namespace patrol_bt
